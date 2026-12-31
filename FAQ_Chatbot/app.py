
import os
import re
import gradio as gr
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

faqs = {
    "What is Python?": "Python is a high-level, interpreted and general-purpose programming language.",
    "Who developed Python?": "Python was developed by Guido van Rossum and first released in 1991.",
    "What are the features of Python?": "Python is easy to learn, readable, interpreted, portable and supports object-oriented programming.",
    "What is a variable in Python?": "A variable is a name used to store data in Python.",
    "What are Python data types?": "Common Python data types include int, float, str, bool, list, tuple, set and dictionary.",
    "What is a list in Python?": "A list is an ordered and mutable collection that can store multiple items.",
    "What is a tuple in Python?": "A tuple is an ordered and immutable collection of elements.",
    "What is a dictionary in Python?": "A dictionary stores data in key-value pairs.",
    "What is a set in Python?": "A set is an unordered collection of unique elements.",
    "What is a string in Python?": "A string is a sequence of characters enclosed in quotes.",
    "What is type casting?": "Type casting means converting a value from one data type to another.",
    "What is a conditional statement?": "Conditional statements like if, elif and else execute code based on conditions.",
    "What is a for loop?": "A for loop is used to iterate over a sequence such as a list or string.",
    "What is a while loop?": "A while loop repeatedly executes code as long as a condition is true.",
    "What is a function in Python?": "A function is a reusable block of code that performs a specific task.",
    "What is the use of return?": "The return statement sends a result back from a function.",
    "What is a lambda function?": "A lambda function is a small anonymous function defined using the lambda keyword.",
    "What is recursion?": "Recursion is a technique in which a function calls itself.",
    "What is a module in Python?": "A module is a Python file containing reusable code such as functions and variables.",
    "What is a Python library?": "A library is a collection of reusable code that helps perform different tasks.",
    "What is object oriented programming?": "Object-oriented programming is a programming approach based on classes and objects.",
    "What is a class in Python?": "A class is a blueprint used to create objects.",
    "What is an object in Python?": "An object is an instance of a class.",
    "What is inheritance?": "Inheritance allows a class to acquire properties and methods from another class.",
    "What is polymorphism?": "Polymorphism allows the same interface or method name to have different behaviours.",
    "What is encapsulation?": "Encapsulation combines data and methods inside a class and controls access to them.",
    "What is abstraction?": "Abstraction hides implementation details and shows only essential features.",
    "What is exception handling?": "Exception handling manages runtime errors using try, except and finally blocks.",
    "What is the difference between break and continue?": "Break terminates a loop, while continue skips the current iteration.",
    "What is file handling in Python?": "File handling allows Python programs to create, read, write and modify files.",
    "What is NumPy?": "NumPy is a Python library used for numerical computing and working with arrays.",
    "What is Pandas?": "Pandas is a Python library used for data analysis and data manipulation.",
    "What is a comment in Python?": "A comment is a note in code that Python does not execute. Single-line comments start with #.",
    "What is the difference between == and =?": "The = operator assigns a value, while == checks whether two values are equal.",
    "What is the main function in Python?": "Python does not require a main function, but developers commonly use if __name__ == '__main__' to define the program entry point."
}

def preprocess_text(text):
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

faq_questions = list(faqs.keys())

vectorizer = TfidfVectorizer(
    stop_words="english",
    ngram_range=(1, 2)
)

faq_vectors = vectorizer.fit_transform(
    [preprocess_text(q) for q in faq_questions]
)

def chatbot_response(user_question, history=None):
    cleaned_question = preprocess_text(user_question)

    if not cleaned_question:
        return "Please enter a valid question."

    user_vector = vectorizer.transform([cleaned_question])

    scores = cosine_similarity(
        user_vector, faq_vectors
    )[0]

    best_index = scores.argmax()
    best_score = scores[best_index]

    if best_score < 0.05:
        return "Sorry, I could not find a matching FAQ. Please ask a Python-related question."

    return faqs[faq_questions[best_index]]

demo = gr.ChatInterface(
    fn=chatbot_response,
    title="🐍 Python Programming FAQ Chatbot",
    description="Ask questions about Python and get instant answers using TF-IDF and Cosine Similarity.",
    examples=[
        "What is Python?",
        "Explain inheritance",
        "What are Python data types?",
        "What is a function?",
        "Explain exception handling"
    ]
)

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 10000))
    demo.launch(server_name="0.0.0.0", server_port=port)
