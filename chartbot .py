import os
import json
import pickle
import random
import numpy as np
import nltk
from nltk.stem import WordNetLemmatizer
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
import matplotlib.pyplot as plt
import gradio as gr


nltk.download('punkt', quiet=True)
nltk.download('wordnet', quiet=True)
nltk.download('punkt_tab', quiet=True)

lemmatizer = WordNetLemmatizer()

def create_project_structure():
    """Creates folders and generates the dataset if they don't exist."""
    os.makedirs("data", exist_ok=True)
    os.makedirs("models", exist_ok=True)

    data_path = "data/intents.json"
    if not os.path.exists(data_path):
        print("📝 Generating dataset (intents.json)...")
        intents_data = {
            "intents": [
                {
                    "tag": "greeting",
                    "patterns": [
                        "Hi", "Hello", "Hey", "Good morning", "Good afternoon",
                        "Good evening", "What's up", "Howdy", "Greetings", "Hi there"
                    ],
                    "responses": [
                        "Hello! How can I help you today?",
                        "Hi there! What can I do for you?",
                        "Hey! Great to see you. How can I assist?"
                    ]
                },
                {
                    "tag": "goodbye",
                    "patterns": [
                        "Bye", "Goodbye", "See you later", "Take care", "Farewell",
                        "I'm leaving", "Talk to you later", "Catch you later", "Later", "Good night"
                    ],
                    "responses": [
                        "Goodbye! Have a great day!",
                        "See you later! Take care.",
                        "Farewell! Feel free to come back anytime."
                    ]
                },
                {
                    "tag": "thanks",
                    "patterns": [
                        "Thanks", "Thank you", "Thank you so much", "Thanks a lot",
                        "I appreciate it", "Much appreciated", "Cheers", "That helped"
                    ],
                    "responses": [
                        "You're welcome!",
                        "Happy to help!",
                        "Anytime! Let me know if you need anything else."
                    ]
                },
                {
                    "tag": "help",
                    "patterns": [
                        "Help", "I need help", "Can you help me?", "What can you do?",
                        "What are your capabilities?", "How does this work?", "I'm stuck"
                    ],
                    "responses": [
                        "I can answer questions, provide information, and help you with various topics. Just ask!",
                        "Sure! I'm here to assist. You can ask me about greetings, information, jokes, and more.",
                        "I'm a chatbot that can help with general queries. What would you like to know?"
                    ]
                },
                {
                    "tag": "joke",
                    "patterns": [
                        "Tell me a joke", "Make me laugh", "Say something funny",
                        "Got any jokes?", "Joke please", "Entertain me"
                    ],
                    "responses": [
                        "Why don't scientists trust atoms? Because they make up everything!",
                        "I told my computer I needed a break. Now it won't stop sending me Kit-Kat ads.",
                        "Why did the Python programmer wear glasses? Because they couldn't C#!"
                    ]
                },
                {
                    "tag": "weather",
                    "patterns": [
                        "What's the weather?", "How's the weather today?", "Is it going to rain?",
                        "Weather forecast", "Tell me the weather", "Weather update"
                    ],
                    "responses": [
                        "I don't have access to real-time weather data, but you can check weather.com or a local weather app.",
                        "For accurate weather info, I recommend checking your local weather service.",
                        "I can't fetch live weather, but a quick search online will give you up-to-date forecasts!"
                    ]
                },
                {
                    "tag": "about",
                    "patterns": [
                        "Who are you?", "What are you?", "Tell me about yourself",
                        "Are you a bot?", "Are you human?", "What is your name?"
                    ],
                    "responses": [
                        "I'm a chatbot built with Python and scikit-learn! I'm here to assist you.",
                        "I'm an AI-powered chatbot. I use NLP to understand your questions.",
                        "My name is PyBot! I'm a Python-based chatbot designed to help you."
                    ]
                },
                {
                    "tag": "hours",
                    "patterns": [
                        "What are your hours?", "When are you available?", "Are you open 24/7?",
                        "Business hours", "What time do you close?"
                    ],
                    "responses": [
                        "I'm available 24/7! I never sleep.",
                        "As a chatbot, I'm online all the time. Feel free to chat anytime!",
                        "I'm always here for you — day or night!"
                    ]
                },
                {
                    "tag": "name",
                    "patterns": [
                        "What's your name?", "Do you have a name?", "What should I call you?",
                        "Who am I talking to?", "Your name please"
                    ],
                    "responses": [
                        "My name is PyBot!",
                        "You can call me PyBot — your Python-powered assistant.",
                        "I go by PyBot. Nice to meet you!"
                    ]
                },
                {
                    "tag": "age",
                    "patterns": [
                        "How old are you?", "What's your age?", "When were you created?",
                        "Are you new?", "How long have you existed?"
                    ],
                    "responses": [
                        "I'm ageless — just a bunch of clever code!",
                        "Age is just a number, and I don't have one. I'm a bot!",
                        "I was created recently, but I learn fast!"
                    ]
                },
                {
                    "tag": "python",
                    "patterns": [
                        "Tell me about Python", "What is Python?", "Python programming",
                        "Why use Python?", "Python language", "Is Python good?"
                    ],
                    "responses": [
                        "Python is a high-level, interpreted programming language known for its simplicity and readability.",
                        "Python is widely used in web development, data science, AI, and automation. It's a great language to learn!",
                        "Python's clean syntax and powerful libraries make it one of the most popular languages in the world."
                    ]
                },
                {
                    "tag": "machine_learning",
                    "patterns": [
                        "What is machine learning?", "Tell me about ML", "Explain AI",
                        "How does machine learning work?", "What is deep learning?", "Artificial intelligence"
                    ],
                    "responses": [
                        "Machine learning is a subset of AI that enables systems to learn and improve from experience without being explicitly programmed.",
                        "ML algorithms learn patterns from data to make predictions or decisions. I'm a basic example of ML in action!",
                        "Deep learning is a type of ML that uses neural networks. It powers image recognition, NLP, and much more."
                    ]
                },
                {
                    "tag": "contact",
                    "patterns": [
                        "How do I contact you?", "Contact info", "Email address",
                        "Get in touch", "Reach out", "Support contact"
                    ],
                    "responses": [
                        "You can reach out through the platform's support page.",
                        "For support, please visit our contact page or email support@example.com.",
                        "I'm just a bot, but our team can be reached at support@example.com."
                    ]
                },
                {
                    "tag": "default",
                    "patterns": [
                        "I don't know", "Random text", "xyz", "asdf"
                    ],
                    "responses": [
                        "I'm not sure I understand. Could you rephrase that?",
                        "Hmm, I didn't quite catch that. Try asking something else!",
                        "I'm still learning! Could you ask me something different?"
                    ]
                }
            ]
        }

        with open(data_path, 'w') as f:
            json.dump(intents_data, f, indent=4)
        print(" Dataset generated.")
    else:
        print(" Dataset already exists.")


def preprocess_data():
    """Loads data, tokenizes, lemmatizes, and creates Bag of Words."""
    with open('data/intents.json', 'r') as f:
        intents = json.load(f)

    words = []
    classes = []
    documents = []

    for intent in intents['intents']:
        for pattern in intent['patterns']:
            tokens = nltk.word_tokenize(pattern.lower())
            words.extend(tokens)
            documents.append((tokens, intent['tag']))
            if intent['tag'] not in classes:
                classes.append(intent['tag'])

    words = sorted(set([lemmatizer.lemmatize(w.lower()) for w in words if w.isalnum()]))
    classes = sorted(set(classes))


    pickle.dump(words, open('models/words.pkl', 'wb'))
    pickle.dump(classes, open('models/classes.pkl', 'wb'))


    training = []
    for doc in documents:
        bag = [1 if w in doc[0] else 0 for w in words]
        output_row = [0] * len(classes)
        output_row[classes.index(doc[1])] = 1
        training.append([bag, output_row])

    random.shuffle(training)
    training = np.array(training, dtype=object)

    X_train = np.array(list(training[:, 0]))
    y_train = np.array(list(training[:, 1]))

    print(f" Vocabulary Size: {len(words)} | Intents: {len(classes)} | Training Samples: {len(X_train)}")
    return X_train, y_train, words, classes, intents


def train_model(X_train, y_train):
    """Builds and trains the Deep Learning model."""
    model = Sequential([
        Dense(128, input_shape=(len(X_train[0]),), activation='relu'),
        Dropout(0.5),
        Dense(64, activation='relu'),
        Dropout(0.5),
        Dense(len(y_train[0]), activation='softmax')
    ])

    model.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy'])

    print("\n Starting model training (200 epochs)...")
    history = model.fit(X_train, y_train, epochs=200, batch_size=5, verbose=0)

    model.save('models/chatbot_model.keras')
    print(" Model trained and saved to models/chatbot_model.keras")


    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    plt.plot(history.history['accuracy'])
    plt.title('Model Accuracy')
    plt.ylabel('Accuracy')
    plt.xlabel('Epoch')

    plt.subplot(1, 2, 2)
    plt.plot(history.history['loss'])
    plt.title('Model Loss')
    plt.ylabel('Loss')
    plt.xlabel('Epoch')

    plt.tight_layout()
    plt.savefig('models/training_history.png')
    print(" Training history plot saved to models/training_history.png")
    plt.close()

    return model

class ChatBot:
    def __init__(self):
        print("\n Loading trained model and vocabulary...")
        self.model = tf.keras.models.load_model('models/chatbot_model.keras')
        self.words = pickle.load(open('models/words.pkl', 'rb'))
        self.classes = pickle.load(open('models/classes.pkl', 'rb'))
        with open('data/intents.json', 'r') as f:
            self.intents = json.load(f)['intents']
        print(" Chatbot is ready!")

    def predict_intent(self, text):
        tokens = nltk.word_tokenize(text.lower())
        tokens = [lemmatizer.lemmatize(w) for w in tokens if w.isalnum()]
        bag = [1 if w in tokens else 0 for w in self.words]
        bow_array = np.array(bag).reshape(1, -1)

        predictions = self.model.predict(bow_array, verbose=0)[0]
        max_index = np.argmax(predictions)
        confidence = predictions[max_index]
        predicted_tag = self.classes[max_index]

        return predicted_tag, confidence

    def get_response(self, text):
        if not text.strip():
            return "Please type a message."

        predicted_tag, confidence = self.predict_intent(text)

        if confidence < 0.50:
            return f"I'm not entirely sure I understand (Confidence: {confidence:.2f}). Let me connect you with a human agent."

        for intent in self.intents:
            if intent['tag'] == predicted_tag:
                return random.choice(intent['responses'])


def launch_web_ui(bot):
    def chat_interface(message, history):
        return bot.get_response(message)

    ui = gr.ChatInterface(
        fn=chat_interface,
        title="Enterprise Customer Support Bot ",
        description="Ask me about orders, returns, shipping, or talk to a human agent!",
        theme="soft"
    )
    print("\n Launching Web Chat UI...")
    ui.launch(share=False)


if __name__ == "__main__":
    print("CHATBOT")
    


    create_project_structure()


    model_path = 'models/chatbot_model.keras'
    if not os.path.exists(model_path):
        print("\n🏋️ No trained model found. Starting training pipeline...")
        X_train, y_train, words, classes, intents = preprocess_data()
        model = train_model(X_train, y_train)
    else:
        print("\n Trained model already exists. Skipping training...")
        print("(Delete the 'models' folder if you want to retrain)")


    bot = ChatBot()
    launch_web_ui(bot)