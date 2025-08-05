#!/usr/bin/env python3
"""
Train GoDaddy-Style Progressive Problem-Solving Chatbot - DEBUG VERSION
"""

import json
import numpy as np
import nltk
import tensorflow as tf
import pickle
from tensorflow import keras
import os
import random

# Ensure directories exist
os.makedirs('models', exist_ok=True)
os.makedirs('data', exist_ok=True)

def download_nltk_data():
    """Download required NLTK data"""
    try:
        print("📥 Downloading NLTK data...")
        nltk.download('punkt', quiet=True)
        nltk.download('wordnet', quiet=True)
        nltk.download('stopwords', quiet=True)
        print("✅ NLTK data downloaded successfully")
    except Exception as e:
        print(f"⚠️  NLTK download error: {e}")

class GoDaddyStyleTrainer:
    def __init__(self):
        print("🔧 Initializing GoDaddy-Style Trainer...")
        self.words = []
        self.classes = []
        self.documents = []
        self.ignore_words = ['?', '.', ',', '!', ';', ':', '-', '(', ')']
        print("✅ Trainer initialized successfully")

    def prepare_training_data(self, intents_file):
        """Prepare training data from intents file"""
        print(f"📖 Loading training data from: {intents_file}")
        
        try:
            with open('data/intents.json', 'r', encoding='utf-8') as f:
                intents = json.load(f)
            print(f"✅ JSON file loaded successfully")
        except Exception as e:
            print(f"❌ Error loading JSON file: {e}")
            raise

        print(f"📊 Processing intents...")
        # Process each intent
        for intent in intents['intents']:
            for pattern in intent['patterns']:
                # Tokenize each word
                w = nltk.word_tokenize(pattern)
                self.words.extend(w)

                # Add documents in the corpus
                self.documents.append((w, intent['tag']))

                # Add to classes list
                if intent['tag'] not in self.classes:
                    self.classes.append(intent['tag'])

        print(f"📝 Lemmatizing words...")
        # Lemmatize and lower each word and remove duplicates
        from nltk.stem import WordNetLemmatizer
        lemmatizer = WordNetLemmatizer()

        self.words = [lemmatizer.lemmatize(w.lower()) for w in self.words if w not in self.ignore_words]
        self.words = sorted(list(set(self.words)))

        # Sort classes
        self.classes = sorted(list(set(self.classes)))

        print(f"🧠 GoDaddy-Style Training Data Prepared:")
        print(f"   📚 {len(self.documents)} training examples")
        print(f"   🎯 {len(self.classes)} problem-solving intents")
        print(f"   📝 {len(self.words)} unique vocabulary words")

    def create_training_arrays(self):
        """Create training arrays for the neural network"""
        print(f"🔢 Creating training arrays...")
        training = []
        output_empty = [0] * len(self.classes)

        for doc in self.documents:
            bag = []
            pattern_words = doc[0]

            from nltk.stem import WordNetLemmatizer
            lemmatizer = WordNetLemmatizer()
            pattern_words = [lemmatizer.lemmatize(word.lower()) for word in pattern_words]

            # Create bag of words array
            for w in self.words:
                bag.append(1) if w in pattern_words else bag.append(0)

            # Output is '1' for current tag, '0' for other tags
            output_row = list(output_empty)
            output_row[self.classes.index(doc[1])] = 1

            training.append([bag, output_row])

        # Shuffle and convert to numpy array
        random.shuffle(training)
        training = np.array(training, dtype=object)

        # Create train and test lists
        train_x = list(training[:, 0])
        train_y = list(training[:, 1])

        print(f"✅ Training arrays created successfully")
        return np.array(train_x), np.array(train_y)

    def build_problem_solving_model(self, input_shape, output_shape):
        """Build optimized neural network for problem-solving classification"""
        print(f"🤖 Building neural network model...")
        
        model = keras.Sequential([
            keras.layers.Dense(128, input_shape=(input_shape,), activation='relu'),
            keras.layers.Dropout(0.3),
            keras.layers.Dense(64, activation='relu'),
            keras.layers.Dropout(0.3),
            keras.layers.Dense(output_shape, activation='softmax')
        ])

        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.001),
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )

        print(f"✅ Model compiled successfully")
        return model

    def train_and_save(self, train_x, train_y, epochs=200):
        """Train the problem-solving model and save everything"""
        print(f"🚀 Starting model training...")
        
        # Build model
        model = self.build_problem_solving_model(len(train_x[0]), len(train_y[0]))

        print(f"🤖 Training GoDaddy-Style Problem-Solving Model...")
        print(f"   📊 Training samples: {len(train_x)}")
        print(f"   🔤 Input features: {len(train_x[0])}")
        print(f"   🎯 Problem categories: {len(train_y[0])}")
        print(f"   🔄 Training epochs: {epochs}")
        print()

        # Train model with validation split
        print(f"🏋️ Starting training process...")
        try:
            history = model.fit(
                train_x, train_y,
                epochs=epochs,
                batch_size=5,
                validation_split=0.1,
                verbose=1
            )
            print(f"✅ Model training completed successfully!")
        except Exception as e:
            print(f"❌ Error during training: {e}")
            raise

        # Save model
        print(f"💾 Saving model...")
        try:
            model.save('models/chatbot_model.h5')
            print(f"✅ Model saved to: models/chatbot_model.h5")
        except Exception as e:
            print(f"❌ Error saving model: {e}")
            raise

        # Save supporting data
        print(f"💾 Saving supporting data...")
        try:
            with open('models/words.pkl', 'wb') as f:
                pickle.dump(self.words, f)
            print(f"✅ Words saved to: models/words.pkl")

            with open('models/classes.pkl', 'wb') as f:
                pickle.dump(self.classes, f)
            print(f"✅ Classes saved to: models/classes.pkl")
        except Exception as e:
            print(f"❌ Error saving supporting data: {e}")
            raise

        print()
        print("="*50)
        print("✅ GoDaddy-Style Chatbot Training Completed!")
        print(f"   🎯 Final accuracy: {history.history['accuracy'][-1]:.4f}")
        if 'val_accuracy' in history.history:
            print(f"   ✅ Validation accuracy: {history.history['val_accuracy'][-1]:.4f}")
        print(f"   💾 Model saved: models/chatbot_model.h5")
        print(f"   📝 Vocabulary saved: {len(self.words)} words")
        print(f"   🏷️  Classes saved: {len(self.classes)} problem types")

        return history

def main():
    """Main training function"""
    print("🚀 GoDaddy-Style Problem-Solving Chatbot Training")
    print("="*60)
    print("🎯 Building AI that guides users through step-by-step solutions")
    print("🔧 Like GoDaddy's support system - progressive problem solving")
    print("="*60)

    print("DEBUG: Starting main function...")

    # Download NLTK data
    print("DEBUG: About to download NLTK data...")
    download_nltk_data()
    print("DEBUG: NLTK download complete...")

    # Check if intents file exists
    print("DEBUG: Checking if intents file exists...")
    if not os.path.exists('data/intents.json'):
        print("❌ Error: data/intents.json not found!")
        print("🔍 The training data file with problem-solving intents is missing.")
        print("📁 Please ensure the intents file exists with GoDaddy-style training data.")
        return

    print("DEBUG: intents.json file found...")

    try:
        print("DEBUG: About to initialize trainer...")
        # Initialize trainer
        trainer = GoDaddyStyleTrainer()
        print("DEBUG: Trainer initialized...")

        print("DEBUG: About to prepare training data...")
        # Prepare training data
        trainer.prepare_training_data('data/intents.json')
        print("DEBUG: Training data prepared...")

        print("DEBUG: About to create training arrays...")
        # Create training arrays
        train_x, train_y = trainer.create_training_arrays()
        print("DEBUG: Training arrays created...")

        print("DEBUG: About to start training...")
        # Train and save model
        trainer.train_and_save(train_x, train_y, epochs=200)
        print("DEBUG: Training completed...")

        print()
        print("🎉 SUCCESS! Your GoDaddy-style chatbot is ready!")
        print("="*60)
        print("🚀 Next steps:")
        print("   1. Run 'python godaddy_chatbot_app.py' to test")
        print("   2. Open browser to http://localhost:5000")
        print("   3. Try asking about problems like:")
        print("      - 'My order hasn't arrived'")
        print("      - 'Can't add to cart'") 
        print("      - 'Payment failed'")
        print("      - 'Website not working'")
        print()
        print("💡 The chatbot will guide users step-by-step like GoDaddy!")

    except Exception as e:
        print(f"❌ Training failed: {e}")
        import traceback
        print("Full error traceback:")
        traceback.print_exc()

if __name__ == '__main__':
    main()
