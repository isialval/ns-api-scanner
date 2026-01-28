import os
import requests
from flask import Flask, request, jsonify
from transformers import pipeline
from PIL import Image
import io
import numpy as np
import tensorflow as tf
import tensorflow_hub as hub
from googletrans import Translator
from concurrent.futures import ThreadPoolExecutor
from cachetools import TTLCache

app = Flask(__name__)

translator = Translator()
translation_cache = TTLCache(maxsize=1000, ttl=3600)

EDAMAM_APP_ID = os.getenv("EDAMAM_APP_ID")
EDAMAM_APP_KEY = os.getenv("EDAMAM_APP_KEY")
EDAMAM_URL = os.getenv("EDAMAM_URL", "https://api.edamam.com/api/nutrition-data")

PORT = int(os.getenv("PORT", "5000"))
DEBUG = os.getenv("FLASK_DEBUG", "false").lower() in ("1", "true", "yes", "y")

NUTRITION_ENABLED = bool(EDAMAM_APP_ID and EDAMAM_APP_KEY)

model_url = "https://tfhub.dev/google/tf2-preview/mobilenet_v2/classification/4"
model = hub.KerasLayer(model_url)

labels_path = tf.keras.utils.get_file(
    "ImageNetLabels.txt",
    "https://storage.googleapis.com/download.tensorflow.org/data/ImageNetLabels.txt",
)
with open(labels_path, "r") as f:
    labels = f.read().splitlines()


def get_nutritional_info(ingredient: str):
    if not NUTRITION_ENABLED:
        return None

    quantity = 100
    query = f"{quantity} grams {ingredient}"
    params = {
        "app_id": EDAMAM_APP_ID,
        "app_key": EDAMAM_APP_KEY,
        "ingr": query,
    }

    response = requests.get(EDAMAM_URL, params=params, timeout=15)

    if response.status_code == 200:
        data = response.json()
        nutrients = data.get("totalNutrients", {})

        kcal = nutrients.get("ENERC_KCAL", {}).get("quantity", 0)
        protein = nutrients.get("PROCNT", {}).get("quantity", 0)
        fat = nutrients.get("FAT", {}).get("quantity", 0)
        sugar = nutrients.get("SUGAR", {}).get("quantity", 0)
        carbohydrates = nutrients.get("CHOCDF", {}).get("quantity", 0)

        if kcal == 0 and protein == 0 and fat == 0 and sugar == 0 and carbohydrates == 0:
            return None

        return {
            "name": ingredient,
            "kcal": round(kcal, 2),
            "protein": round(protein, 2),
            "fat": round(fat, 2),
            "sugar": round(sugar, 2),
            "carbohydrates": round(carbohydrates, 2),
        }

    print(f"Error getting nutritional info for {ingredient}: {response.status_code}")
    return None


pipe = pipeline("image-segmentation", model="prem-timsina/segformer-b0-finetuned-food")


def load_image(image_data):
    try:
        img = Image.open(io.BytesIO(image_data)).convert("RGB")
        img.thumbnail((512, 512))
        return img
    except Image.UnidentifiedImageError as e:
        print(f"Error identifying the image: {e}")
        return None


def identify_ingredients(image_data):
    img = load_image(image_data)
    if img is None:
        return []

    try:
        results = pipe(img)
        ingredients = list(
            {result["label"] for result in results if result["label"].lower() != "background"}
        )
        return ingredients
    except Exception as e:
        print(f"Error identifying ingredients: {e}")
        return []


def identify_food(image_data):
    try:
        img = Image.open(io.BytesIO(image_data)).resize((224, 224))
        img = np.array(img) / 255.0
        img = img[np.newaxis, ...]
        predictions = model(img)
        predicted_label = labels[np.argmax(predictions)]
        return predicted_label
    except Exception as e:
        print(f"Error identifying food: {e}")
        return "Unknown Food"


def translate_to_spanish(text):
    if text in translation_cache:
        return translation_cache[text]

    try:
        translation = translator.translate(text, dest="es")
        translation_cache[text] = translation.text
        return translation.text
    except Exception as e:
        print(f"Error translating text: {e}")
        return text


def correct_translation(translation):
    corrections = {
        "pato de pollo": "pato/pollo",
        "helado": "crema",
        "cilantro como": "cilantro",
    }
    return corrections.get(translation.lower(), translation)


@app.route("/identify", methods=["POST"])
def identify():
    if "image" not in request.files:
        return jsonify({"error": "No image file provided"}), 400

    image_file = request.files["image"]
    image_data = image_file.read()

    with ThreadPoolExecutor() as executor:
        food_future = executor.submit(identify_food, image_data)
        ingredients_future = executor.submit(identify_ingredients, image_data)

        food_label = food_future.result()
        ingredients = ingredients_future.result()

    nutritional_info = []
    if NUTRITION_ENABLED:
        with ThreadPoolExecutor() as executor:
            futures = [executor.submit(get_nutritional_info, ingredient) for ingredient in ingredients]
            for future in futures:
                info = future.result()
                if info:
                    nutritional_info.append(info)

    food_label_es = correct_translation(translate_to_spanish(food_label))
    for info in nutritional_info:
        info["name"] = correct_translation(translate_to_spanish(info["name"]))

    response = {"food": food_label_es, "ingredients": nutritional_info}
    if not NUTRITION_ENABLED:
        response["warning"] = "Nutrition disabled: set EDAMAM_APP_ID and EDAMAM_APP_KEY"

    return jsonify(response)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=PORT, debug=DEBUG)
