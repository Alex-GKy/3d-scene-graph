import json

import numpy as np
import openai
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_core.tools import tool

# Load environment variables
load_dotenv(override=True)

"""Initialize the chatbot with USD file context"""

# Start a conversation for memory management
conversation = openai.conversations.create()

print(f"Starting conversation with ID {conversation.id}")
print("Loading USD file context...")

# Read the content of minimal.usda
usda_file = "DATA/demo_scene_c.usda"
# usda_file = "minimal.usda"
usda_file = "DATA/demo_scene_c_minimal.usda"

with open(usda_file, "r") as f:
    usd_content = f.read()

system_prompt = (f"You're a spatial data analyst. "
                 f"You have read the following USD file which contains a "
                 f"scene:"
                 f"{usd_content} "
                 f"You only read this file, do not analyse the file yet."
                 f"The file is only an abstraction of a complete point cloud."
                 f"If you can't answer a question about the scene from the "
                 f"USD file, consider using tools to do more advanced "
                 f"computations."
                 f"Prefer giving high-level, human friendly answers - only "
                 f"give technical details when explicitly asked")


@tool(parse_docstring=True)
def calculate_point_cloud_distance(object_id_1: str,
                                   object_id_2: str) -> float | None:

    """Calculate distance between two objects using point cloud data.
    
    Args:
        object_id_1: ID of the first object.
        object_id_2: ID of the second object.
    """

    print(f"\nGetting objects from the point cloud file")
    from app import objects

    if object_id_1 not in objects or object_id_2 not in objects:
        return None

    obj1_points = objects[object_id_1]['points'][['x', 'y', 'z']].values
    obj2_points = objects[object_id_2]['points'][['x', 'y', 'z']].values

    # use the distance between the two centroids
    return np.linalg.norm(
        objects[object_id_1]['centroid'] - objects[object_id_2]['centroid'])


llm = init_chat_model("gpt-4o", model_provider="openai").bind_tools(
    [calculate_point_cloud_distance])

messages = [SystemMessage(system_prompt)]

ai_msg = llm.invoke(messages)

# tools = [
#
#     {
#         "type": "function",
#         "name": "calculate_point_cloud_distance",
#         "description": "Calculate the distance between two objects in a "
#                        "point cloud using their identifiers",
#         "strict": True,
#         "parameters": {
#             "type": "object",
#             "required": [
#                 "object_id_1",
#                 "object_id_2"
#             ],
#             "properties": {
#                 "object_id_1": {
#                     "type": "string",
#                     "description": "Identifier of the first object in the "
#                                    "point cloud, e.g., 'chair_1'."
#                 },
#                 "object_id_2": {
#                     "type": "string",
#                     "description": "Identifier of the second object in the "
#                                    "point cloud, e.g., 'table_2'."
#                 }
#             },
#             "additionalProperties": False
#         }
#     }
# ]
#
# # Alternative: fine-tuning via prompting
# # prompt += "refuse to answer anything else than questions about the USD file"
#
# response = client.responses.create(
#     model="gpt-5",
#     input=system_prompt,
#     conversation=conversation.id,
# )

print("✓ USD file loaded successfully!")

print("\n" + "=" * 50)
print("Interactive USD Scene Chatbot Ready!")
print("Type 'quit' or 'exit' to end the conversation")
print("=" * 50 + "\n")

for tool_call in ai_msg.tool_calls:
    selected_tool = {"calculate_point_cloud_distance": calculate_point_cloud_distance}[tool_call["name"]]
    tool_msg = selected_tool.invoke(tool_call)
    messages.append(tool_msg)

ai_msg = llm.invoke(messages)

"""Main interactive chat loop"""
while True:
    try:

        # get user input and format
        user_input = input("\nYou: ").strip()

        if user_input.lower() in ['quit', 'exit', 'q']:
            print("\nGoodbye! Thanks for using the USD Scene Chatbot.")
            break

        if not user_input:
            continue

        messages.append(HumanMessage(user_input))

        ai_msg = llm.invoke(messages)
        messages.append(ai_msg)

        print("\nAnalyzing...")


        for tool_call in ai_msg.tool_calls:
            selected_tool = {"calculate_point_cloud_distance": calculate_point_cloud_distance}[tool_call["name"]]
            tool_msg = selected_tool.invoke(tool_call)
            messages.append(tool_msg)

        ai_msg = llm.invoke(messages)
        print(f"\nAssistant: {ai_msg.content}")

    except KeyboardInterrupt:
        print("\n\nGoodbye! Thanks for using the USD Scene Chatbot.")
        break
    except Exception as e:
        print(f"\nError: {str(e)}")
        print("Please try again.")
