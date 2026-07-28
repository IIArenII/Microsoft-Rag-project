from foundry_local_sdk import Configuration, FoundryLocalManager

print("1. Initializing Foundry Local SDK...")
# Configure the SDK and give our local application a name
config = Configuration(app_name="local_rag_assistant")
FoundryLocalManager.initialize(config)
manager = FoundryLocalManager.instance

print("2. Searching for 'phi-3.5-mini' in the local model catalog...")
# Select the lightweight yet powerful Microsoft model
model = manager.catalog.get_model("phi-3.5-mini")

# If the model hasn't been downloaded to your computer yet, download it automatically
if not model.is_cached:
    print("\n[INFO] Model not found locally.")
    print("Downloading from Microsoft servers...")
    print("This may take a few minutes depending on your internet speed (Please wait)...\n")
    model.download(show_progress=True)

print("3. Loading the model into the local AI inference engine...")
model.load()

print("4. Sending a prompt to the local model...")
# Create a chat client to handle the conversation pipeline
client = model.get_chat_client()
messages = [{"role": "user", "content": "Hello! You are an offline AI running locally on my computer. Can you introduce yourself in one short sentence?"}]

# Get the response completely offline
result = client.complete_chat(messages)

print("\n--- AI Model Response ---")
print(result.choices[0].message.content)