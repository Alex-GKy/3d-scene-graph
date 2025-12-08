import openai
from dotenv import load_dotenv

load_dotenv(override=True)
client = openai.OpenAI()

conversation = openai.conversations.create()
print(f"Started conversation {conversation.id}")

with open("demo_scene_c.usda", "r") as f:
    usd_content = f.read()

system_prompt = (f"You're a spatial data analyst. "
                 f"You have read the following USD file which contains a "
                 f"scene: {usd_content} "
                 f"Answer questions about the objects and their "
                 f"relationships.")

response = client.responses.create(
    model="gpt-4o",
    instructions=system_prompt,
    input=f"What do you think this room is used for?",
    conversation=conversation.id
)
print(response.output_text)

