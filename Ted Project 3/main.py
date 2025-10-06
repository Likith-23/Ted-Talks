# --- Knowledge Base Definition ---
knowledge_base = { # Initializes a Python dictionary named 'knowledge_base' to store question-answer pairs.
    "hello": "Hello! How can I help you today?", # A key-value pair where the key ("hello") is a trigger phrase and the value is the corresponding answer.
    "hi": "Hi there! What can I do for you?", # Another greeting pair.
    "what time is lunch": "Lunch is served from 12:40 PM to 1:50 PM.", # A specific question and its answer.
    "who is the principal": "Our principal is Mr. Shouqat.", # Principal's name lookup.
    "what is the school mascot": "Our school does not have a mascot. Teachers could we have a mascot?🥺", # Mascot question with a fun, custom answer.
    "how are you": "I'm a computer program, so I'm doing great! Thanks for asking.", # Bot status query.
    "bye": "Goodbye! Have a great day.", # A closing message.
    "thanks": "You're welcome!", # A simple acknowledgment.
    "when is the next test?": "I don't have access to specific test dates, but you can check your class syllabus for that information.", # A question the bot cannot answer directly.
    "how can i join the basketball team?": "To join the basketball team, please speak with Coach Asher or visit the sports office for a tryout schedule.", # Information on joining a team.
    
} # Closes the knowledge base dictionary.

# --- Chatbot Logic Function ---
def get_response(user_input): # Defines a function named 'get_response' that takes the user's input as its argument.
    user_input = user_input.lower() # Converts the entire user input to lowercase to ensure case-insensitive matching (e.g., "Hello" matches "hello").
    
    for key in knowledge_base: # Starts a loop that iterates through every key (question/phrase) in the 'knowledge_base' dictionary.
        if key in user_input: # Checks if the current 'key' (e.g., "what time is lunch") is found anywhere within the user's input string.
            return knowledge_base[key] # If a match is found, it immediately returns the corresponding answer (value) from the dictionary and exits the function.
    
    return "I'm sorry, I don't understand that. Please ask me about a different school topic." # If the loop completes without finding any matching key, this default fallback message is returned.

# --- Main Interaction Loop ---
print("Chatbot: Hello! I'm your school's AI assistant. Ask me anything!") # Prints the chatbot's initial greeting to the console.
while True: # Starts an infinite loop, which keeps the chatbot running until the 'break' condition is met.
    user_message = input("You: ") # Prompts the user to enter a message and stores it in the 'user_message' variable.
    
    if user_message.lower() in ["quit", "bye", "goodbye"]: # Converts the user's input to lowercase and checks if it is one of the exit commands.
        print("Chatbot: Goodbye!") # Prints a farewell message.
        break # Exits the 'while True' loop, ending the program.
    response = get_response(user_message) # Calls the 'get_response' function with the user's message to get the appropriate answer.
    print(f"Chatbot: {response}") # Prints the final response from the chatbot, formatted using an f-string.