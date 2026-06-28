import tkinter as tk
import joblib
# Load the trained model
model = joblib.load("spam_model.pkl")

# Load the TF-IDF vectorizer
vectorizer = joblib.load("vectorizer.pkl")
def check_message():

    # Get the text from the text box
    message = message_box.get("1.0", tk.END)

    # Convert message into TF-IDF features
    message_features = vectorizer.transform([message])

    # Predict
    prediction = model.predict(message_features)

    # Display result
    if prediction[0] == 1:
        result_label.config(text="Prediction: Spam Email")
    else:
        result_label.config(text="Prediction: Ham Email")
# Create the main window
window = tk.Tk()

# Window title
window.title("Spam Email Classifier")

# Window size
window.geometry("600x450")

# ---------------- Heading ----------------
heading = tk.Label(
    window,
    text="Spam Email Classifier",
    font=("Arial", 18, "bold")
)

heading.pack(pady=15)

# ---------------- Instruction ----------------
instruction = tk.Label(
    window,
    text="Enter your message below:",
    font=("Arial", 12)
)

instruction.pack()

# ---------------- Text Box ----------------
message_box = tk.Text(
    window,
    height=10,
    width=60,
    font=("Arial", 11)
)

message_box.pack(pady=10)
# ---------------- Button ----------------
check_button = tk.Button(
    window,
    text="Check Message",
    font=("Arial", 12),
    width=20,
    command=check_message
)

check_button.pack(pady=10)
result_label = tk.Label(
    window,
    text="Prediction:",
    font=("Arial", 14, "bold")
)

result_label.pack(pady=20)

# Run GUI
window.mainloop()
