import os
import requests
from bs4 import BeautifulSoup
from pymongo import MongoClient
from dotenv import load_dotenv

load_dotenv()

MONGO_URI = os.getenv("MONGO_URI")

client = MongoClient(MONGO_URI)

db = client["ingredients"]
recipes = db["final_data"]

def get_image(url):

    try:
        headers = {
            "User-Agent": "Mozilla/5.0"
        }

        response = requests.get(
            url,
            headers=headers,
            timeout=10
        )

        soup = BeautifulSoup(
            response.text,
            "html.parser"
        )

        image_tag = soup.find(
            "meta",
            property="og:image"
        )

        if image_tag:
            return image_tag["content"]

    except Exception as e:
        print("Error:", e)

    return None


count = 0

for recipe in recipes.find():

    url = recipe.get("URL")

    if not url:
        continue

    image = get_image(url)

    if image:

        recipes.update_one(
            {"_id": recipe["_id"]},
            {
                "$set": {
                    "image": image
                }
            }
        )

        count += 1

        print(
            f"{count}. Updated:",
            recipe["RecipeName"]
        )

print("Done")