
from openai import OpenAI
from dotenv import load_dotenv

# expect a .env file containing OPENAI_API_KEY="sk-proj-iBcKBIzmO-CbJ_oKQul4dOAd0oX...
load_dotenv(override=True)
client = OpenAI()

# Read the content of the usd file
usda_file = "DATA/demo_scene_c.usda"

with open(usda_file, "r") as f:
    usd_content = f.read()

messages = [{
    "role": "user",
    "content": usd_content
}]

response = client.chat.completions.create(
    model="gpt-4o",
    messages=messages
)

print(response.choices[0].message.content)

messages.append({
    "role": "assistant",
    "content": response.choices[0].message.content
})

messages.append({
    "role": "user",
    "content": "What was my first question?"
})

# Try to follow up
response = client.chat.completions.create(
    model="gpt-4o",
    messages=messages
)
print(response.choices[0].message.content)
