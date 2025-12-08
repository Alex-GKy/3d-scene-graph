import openai
from dotenv import load_dotenv

import json
import numpy as np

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

def calculate_point_cloud_distance(object_id_1, object_id_2):

    """Calculate distance between two objects using point cloud data."""
    print(f"\nGetting objects from the point cloud file")
    from app import objects

    if object_id_1 not in objects or object_id_2 not in objects:
        return None

    obj1_points = objects[object_id_1]['points'][['x', 'y', 'z']].values
    obj2_points = objects[object_id_2]['points'][['x', 'y', 'z']].values

    # use the distance between the two centroids
    return np.linalg.norm(
        objects[object_id_1]['centroid'] - objects[object_id_2]['centroid'])

tools = [

    {
        "type": "function",
        "name": "calculate_point_cloud_distance",
        "description": "Calculate the distance between two objects in a "
                       "point cloud using their identifiers",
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
                    "description": "Identifier of the first object in the "
                                   "point cloud, e.g., 'chair_1'."
                },
                "object_id_2": {
                    "type": "string",
                    "description": "Identifier of the second object in the "
                                   "point cloud, e.g., 'table_2'."
                }
            },
            "additionalProperties": False
        }
    }
]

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

      # Check if model wants to call a function
      for item in response.output:
          if item.type == "function_call":
              print(f"\n[Model decided to use {item.name}]")

              if item.name == "calculate_point_cloud_distance":
                  arguments = json.loads(item.arguments)
                  distance = calculate_point_cloud_distance(**arguments)

                  tool_response = {
                      "type": "function_call_output",
                      "call_id": item.call_id,
                      "output": json.dumps({
                          # make sure this is a proper float
                          "distance": distance
                      })
                  }

                  response = client.responses.create(
                      model="gpt-4o",
                      conversation=conversation.id,
                      input=[tool_response]
                  )

      print(f"\nAssistant: {response.output_text}")

