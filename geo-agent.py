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

while True:
      user_input = input("\nYou: ").strip()

      if user_input.lower() in ['quit', 'exit']:
          break

      if not user_input:
          continue

      response = client.responses.create(
          model="gpt-4o",
          instructions=system_prompt,
          input=user_input,
          conversation=conversation.id
      )

      print(f"\nAssistant: {response.output_text}")

