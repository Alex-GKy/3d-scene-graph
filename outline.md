

### Start with this

import openai
from dotenv import load_dotenv

# .env file with OPENAI_API_KEY="xyz..."
load_dotenv(override=True)
client = openai.OpenAI()

conversation = openai.conversations.create()
print(f"Started conversation {conversation.id}")

response = client.responses.create(
  model="gpt-4o",
  input="Hi how are you!",
  conversation=conversation.id
)
print(response.output_text)


### Explain conversations and why they are important

### Add USD file

with open("demo_scene_c.usda", "r") as f:
    usd_content = f.read()

input=f"What's in this scene: {usd_content}",

### Add a prompt

system_prompt = (f"You're a spatial data analyst. "
                 f"You have read the following USD file which contains a "
                 f"scene: {usd_content} "
                 f"Answer questions about the objects and their "
                 f"relationships.")


### add instructions

response = client.responses.create(
    model="gpt-4o",
    instructions=system_prompt,
    input=f"What's in the scene?",
    conversation=conversation.id
)

### show some spatial understanding?
input=f"What do you think this room is used for?",

### Add the chat loop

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
          conversation=conversation.id
      )

      print(f"\nAssistant: {response.output_text}")

### Ask some questions

"""
How many tables are in the scene? 

What's the distance between table 0 and table 2?   

"""

### We see that it does calculate, but it uses whatever data it has in the 
### USD file... this is great because it's fast and flexible, but maybe we 
### have some super specific algorithm that is much more accurate and runs 
### on the point cloud. What to do?
### We can allow the assistant to do a so-called function calling, which means 
### it uses other tools to complete its work. A popular example is web search, but
### OpenAI can do a lot more, even use an own computer with a browser.
### In our case, we want to use a more specialized function to calculate
### distances


### first, add a more extensive prompt:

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

### then, add imports and also add an import from another file
import json
import pandas as pd
from scipy.spatial.distance import cdist

### also, add the distance calculation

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


### but now, we need to tell it that it actually has this tool, and for that
### we need a tool definition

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

### and also add the tools to the call to the llm

response = client.responses.create(
    model="gpt-4o",
    instructions=system_prompt,
    input=user_input,
    conversation=conversation.id,
    tools=tools
)

### Explain that this tells the LLM when it can use this function - for what
### and then tells us that it wants to do something, and we need to handle
### this and return the result


### debug into the function call

### add the function call below the response in the chat loop

# Check if model wants to call a function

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


##########
### STARTER WITH MEMORY HERE ###########-------------------------
##########
### STARTER FILE

from openai import OpenAI
from dotenv import load_dotenv

# expect a .env file containing OPENAI_API_KEY="sk-proj-iBcKBIzmO-CbJ_oKQul4dOAd0oX...
load_dotenv(override=True)
client = OpenAI()


### First hello world


response = client.chat.completions.create(
    model="gpt-4o",
    messages=[{
        "role": "user",
        "content": "Hi how are you?"
    }]
)


### Add the USD file

# Read the content of the usd file
usda_file = "DATA/demo_scene_c.usda"

with open(usda_file, "r") as f:
    usd_content = f.read()

messages = []

response = client.chat.completions.create(
    model="gpt-4o",
    messages=[{
        "role": "user",
        "content": usd_content
    }]
)

print(response.choices[0].message.content)


### Try to follow up

# Try to follow up
response = client.chat.completions.create(
    model="gpt-4o",
    messages="What was my first message?"
)
print(response.choices[0].message.content)


### Add memory

messages.append({
    "role": "assistant",
    "content": response.choices[0].message.content
})

messages.append({
    "role": "user",
    "content": "What was my first question?"
})

### Also add the messages array at the beginning

messages = [{
    "role": "user",
    "content": usd_content
}]

response = client.chat.completions.create(
    model="gpt-4o",
    messages=messages
)

### show the message stack

