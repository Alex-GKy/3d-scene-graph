import openai
from dotenv import load_dotenv

import json
import pandas as pd
from scipy.spatial.distance import cdist

# .env file with OPENAI_API_KEY="xyz..."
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

def calculate_object_distance(object_id_1, object_id_2):
    """Calculate minimum distance between two bounding boxes."""

    print(f"\nCalculating distance between {object_id_1} and {object_id_2}")

    # Load bounding boxes
    bounding_boxes = pd.read_csv('./DATA/bounding_boxes.csv', delimiter=';')

    obj1_corners = bounding_boxes[bounding_boxes['object_label'] == object_id_1][['x', 'y', 'z']].values
    obj2_corners = bounding_boxes[bounding_boxes['object_label'] == object_id_2][['x', 'y', 'z']].values

    if len(obj1_corners) == 0 or len(obj2_corners) == 0:
        return None

    # Calculate all pairwise distances and return the minimum
    distances = cdist(obj1_corners, obj2_corners)
    return float(distances.min())

tools = [
    {
        "type": "function",
        "name": "calculate_object_distance",
        "description": "Calculate the minimum distance between two objects "
                       "using their bounding boxes",
        "strict": True,
        "parameters": {
            "type": "object",
            "required": [
                "object_id_1",
                "object_id_2"
            ],
            "properties": {
                "object_id_1": {
                    "type": "string",
                    "description": "Identifier of the first object, "
                                   "e.g., 'chair_1'."
                },
                "object_id_2": {
                    "type": "string",
                    "description": "Identifier of the second object, "
                                   "e.g., 'table_2'."
                }
            },
            "additionalProperties": False
        }
    }
]


print("Interactive USD Scene Chatbot Ready!")
print("Type 'quit' or 'exit' to end the conversation")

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
          conversation=conversation.id,
          tools=tools
      )

      for item in response.output:
          if item.type == "function_call":
              print(f"\n[Model decided to use {item.name}]")

              if item.name == "calculate_object_distance":
                  arguments = json.loads(item.arguments)
                  distance = calculate_object_distance(**arguments)

                  print(f"Distance: {distance}")

                  tool_response = {
                      "type": "function_call_output",
                      "call_id": item.call_id,
                      "output": json.dumps({
                          "distance": distance
                      })
                  }

                  response = client.responses.create(
                      model="gpt-4o",
                      conversation=conversation.id,
                      input=[tool_response]
                  )

      print(f"\nAssistant: {response.output_text}")