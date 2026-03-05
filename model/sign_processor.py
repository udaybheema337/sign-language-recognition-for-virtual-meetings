# sign_processor.py
import time
import json

class SignProcessor:
    def __init__(self):
        self.current_word = ""
        self.sentence = ""
        self.last_prediction = ""
        self.stability_counter = 0
        self.STABILITY_THRESHOLD = 5  # to avoid flickering predictions
        self.last_prediction_time = 0
        self.cooldown = 2.0  # seconds

    def process_prediction(self, prediction: str):
        """
        Processes a single prediction and returns a message to broadcast if
        the caption display needs to be updated.
        """
        current_time = time.time()
        
        # ✅ FIX: If no hands are detected, main.py sends "NONE"
        if prediction == "NONE":
            self.stability_counter = 0
            self.last_prediction = "NONE"
            # Return a message to clear the "Letter:" part of the UI
            return {
                "type": "sign_caption",
                "letter": "", # Clear the letter
                "word": self.current_word,
                "sentence": self.sentence
            }
        # --- END FIX ---

        # --- 1. Stability Check ---
        if prediction == self.last_prediction:
            self.stability_counter += 1
        else:
            self.stability_counter = 0
            self.last_prediction = prediction
            
        caption_update = {
            "type": "sign_caption",
            "letter": prediction,
            "word": self.current_word,
            "sentence": self.sentence
        }
        
        # --- 2. Cooldown and Stability Check ---
        if self.stability_counter < self.STABILITY_THRESHOLD or (current_time - self.last_prediction_time < self.cooldown):
            # If not stable or on cooldown, just send the current state
            return caption_update

        # --- 3. Process the Stable Prediction ---
        self.stability_counter = 0
        self.last_prediction_time = current_time  # Update time
        
        final_sentence_to_broadcast = ""

        if prediction == "SPACE":
            self.sentence += self.current_word + " "
            self.current_word = ""

        elif prediction == "OK":
            self.sentence += self.current_word
            self.current_word = ""
            if self.sentence.strip():
                print(f"Final Sentence: {self.sentence}")
                final_sentence_to_broadcast = self.sentence
            self.sentence = ""  # Reset after speaking/sending

        elif prediction == "DEL":
            if len(self.current_word) > 0:
                self.current_word = self.current_word[:-1]
                
        else:
            # It's a letter, add it to the word
            self.current_word += prediction

        # Send an update with the new state
        caption_update["word"] = self.current_word
        caption_update["sentence"] = self.sentence
        
        if final_sentence_to_broadcast:
             # This adds the final sentence to the message
             caption_update["final_sentence"] = final_sentence_to_broadcast

        return caption_update