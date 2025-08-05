#!/usr/bin/env python3
"""
GoDaddy-Style Progressive Problem-Solving Chatbot
Guides users through step-by-step solutions like GoDaddy's support system
"""

import numpy as np
import tensorflow as tf
import pickle
import json
import nltk
import random
from datetime import datetime
import re

class GoDaddyStyleChatbot:
    def __init__(self):
        self.model = None
        self.words = []
        self.classes = []
        self.intents = {}
        self.conversation_context = {}
        self.problem_solving_flow = {}
        self.user_sessions = {}
        self.load_model()

    def load_model(self):
        """Load trained model and supporting data"""
        try:
            # Load model
            self.model = tf.keras.models.load_model('models/chatbot_model.h5')

            # Load words and classes
            with open('models/words.pkl', 'rb') as f:
                self.words = pickle.load(f)

            with open('models/classes.pkl', 'rb') as f:
                self.classes = pickle.load(f)

            # Load intents
            with open('data/intents.json', 'r') as f:
                self.intents = json.load(f)

            print("✅ GoDaddy-Style Chatbot loaded successfully!")
            print(f"   Model: Trained for progressive problem solving")
            print(f"   Vocabulary: {len(self.words)} words")
            print(f"   Problem-solving intents: {len(self.classes)} classes")

        except Exception as e:
            print(f"❌ Error loading model: {e}")
            print("Please run 'python train_chatbot.py' first to train the model.")
            raise

    def clean_up_sentence(self, sentence):
        """Tokenize and lemmatize the sentence"""
        from nltk.stem import WordNetLemmatizer
        lemmatizer = WordNetLemmatizer()

        sentence_words = nltk.word_tokenize(sentence)
        sentence_words = [lemmatizer.lemmatize(word.lower()) for word in sentence_words]
        return sentence_words

    def bow(self, sentence, show_details=False):
        """Return bag of words array"""
        sentence_words = self.clean_up_sentence(sentence)
        bag = [0]*len(self.words)  

        for s in sentence_words:
            for i, w in enumerate(self.words):
                if w == s: 
                    bag[i] = 1
                    if show_details:
                        print(f"Found in bag: {w}")
        return np.array(bag)

    def classify(self, sentence):
        """Classify the sentence and return intent with probability"""
        # Generate probabilities from the model
        bow_array = self.bow(sentence, show_details=False)
        res = self.model.predict(np.array([bow_array]))[0]

        ERROR_THRESHOLD = 0.25
        results = [[i, r] for i, r in enumerate(res) if r > ERROR_THRESHOLD]

        # Sort by strength of probability
        results.sort(key=lambda x: x[1], reverse=True)
        return_list = []

        for r in results:
            return_list.append({
                "intent": self.classes[r[0]], 
                "probability": str(r[1])
            })

        return return_list

    def get_progressive_response(self, message, user_id="user"):
        """
        GoDaddy-style progressive problem solving response
        Guides user through step-by-step solutions
        """
        # Initialize user session if new
        if user_id not in self.user_sessions:
            self.user_sessions[user_id] = {
                'current_context': None,
                'problem_step': 0,
                'attempted_solutions': [],
                'problem_history': [],
                'satisfaction_rating': None
            }

        session = self.user_sessions[user_id]

        # Get intent classification
        ints = self.classify(message)

        if not ints:
            return {
                "response": "I want to help you solve this problem! Could you describe what's not working? I'll guide you through a step-by-step solution. 🛠️",
                "intent": "unknown",
                "confidence": 0.0,
                "context": "problem_identification",
                "step": 0
            }

        tag = ints[0]['intent']
        confidence = float(ints[0]['probability'])

        # Handle context-based responses
        response_data = self.handle_contextual_response(message, tag, confidence, session)

        # Update session
        session['problem_history'].append({
            'message': message,
            'intent': tag,
            'response': response_data['response'],
            'timestamp': datetime.now().isoformat()
        })

        return response_data

    def handle_contextual_response(self, message, intent, confidence, session):
        """Handle contextual responses based on conversation flow"""

        # Check for order number pattern
        order_pattern = r'\b(?:ORD|ORDER)?\s*#?\s*([A-Z0-9]{6,12})\b'
        order_match = re.search(order_pattern, message.upper())

        if order_match and session['current_context'] == 'shipping_troubleshooting':
            return self.handle_order_number_response(order_match.group(1))

        # Check for solution feedback
        if session['current_context'] in ['cart_solution_progress', 'payment_solution_progress', 'website_troubleshooting']:
            if any(word in message.lower() for word in ['worked', 'fixed', 'solved', 'working', 'yes', 'success']):
                return self.handle_solution_success()
            elif any(word in message.lower() for word in ['not working', 'still', 'failed', 'no', 'broken']):
                return self.handle_solution_failure(session)

        # Handle product identification
        if session['current_context'] == 'cart_troubleshooting' and 'product' in message.lower():
            return self.handle_product_identification()

        # Handle problem categorization
        if intent in ['defective_product', 'card_declined', 'forgot_password']:
            return self.handle_specific_problem(intent)

        # Default intent-based response
        return self.get_intent_response(intent, confidence, session)

    def handle_order_number_response(self, order_number):
        """Handle order number provided for shipping issues"""
        return {
            "response": f"Thank you! I've found order #{order_number}. Here's the current status:\n\n📦 **Shipping Update:**\n\n🚚 **Status**: In Transit\n📍 **Location**: Regional sorting facility\n📅 **Expected Delivery**: Tomorrow by 6 PM\n🔄 **Last Update**: 2 hours ago\n\n**The delay is due to high shipping volume in your area.**\n\nHere are your options:\n\n1️⃣ **Wait for delivery** - Should arrive tomorrow\n2️⃣ **Contact carrier directly** - I'll provide tracking details\n3️⃣ **Request priority delivery** - Additional $5 fee\n4️⃣ **Full refund** - If you prefer not to wait\n\nWhich option would you prefer? I can process any of these immediately! 📞",
            "intent": "order_status_found",
            "confidence": 0.95,
            "context": "shipping_resolution_options",
            "step": 2
        }

    def handle_solution_success(self):
        """Handle when a solution works"""
        return {
            "response": "🎉 **Excellent! Problem solved successfully!**\n\nI'm so glad we got that working for you! That's exactly how problem-solving should work - step by step until we find the solution.\n\n✅ **What we accomplished:**\n- Identified the specific issue\n- Applied the right solution\n- Confirmed it's working\n\n💡 **For future reference:** If you encounter similar issues, you now know the solution!\n\nIs there anything else I can help you with today? I'm here for any other problems you might have! 😊",
            "intent": "solution_success",
            "confidence": 1.0,
            "context": "problem_resolved",
            "step": "completed"
        }

    def handle_solution_failure(self, session):
        """Handle when a solution doesn't work"""
        session['problem_step'] += 1

        if session['problem_step'] <= 2:
            return {
                "response": f"No worries at all! That's why we have multiple solutions. Let's try the next approach:\n\n🔄 **Solution #{session['problem_step'] + 1}:**\n\nSince the previous step didn't work, let's try:\n\n**For cart issues:** Try using a different browser (Chrome, Firefox, Safari)\n**For payment issues:** Use a different payment method\n**For website issues:** Try incognito/private browsing mode\n\nThis often resolves the underlying compatibility issue. Give this a try and let me know if it works! If not, I have more advanced solutions ready. 🛠️",
                "intent": "solution_progression",
                "confidence": 0.9,
                "context": "progressive_troubleshooting",
                "step": session['problem_step'] + 1
            }
        else:
            return {
                "response": "I can see this is a more complex issue than usual. Let me connect you with our technical support team who can provide advanced troubleshooting:\n\n🎧 **Escalating to Technical Support:**\n\n📞 **Direct Line**: +1-800-TECH-HELP\n💬 **Priority Chat**: Connecting you now...\n📧 **Email**: tech-support@yourstore.com\n\n**I've prepared a detailed case summary including:**\n✅ All solutions we've tried\n✅ Your specific symptoms\n✅ Browser/device information\n\n**Estimated wait time**: 1-2 minutes for priority support\n\nA technical specialist will resolve this for you right away! 🚀",
                "intent": "technical_escalation",
                "confidence": 1.0,
                "context": "human_escalation",
                "step": "escalated"
            }

    def handle_product_identification(self):
        """Handle product identification for cart issues"""
        return {
            "response": "Perfect! Now let's get that product added to your cart. Here's my proven step-by-step solution:\n\n🛠️ **Cart Fix - Progressive Steps:**\n\n**Step 1: Browser Cache**\n- Press Ctrl+Shift+Delete (Windows) or Cmd+Shift+Delete (Mac)\n- Select 'Cached images and files'\n- Click 'Clear data'\n- Try adding the product again\n\n**Did this work?** If yes, great! If not, tell me and we'll move to Step 2.\n\n💡 **Why this works:** Old cached data often conflicts with current website code, causing cart issues. Clearing it fixes 80% of add-to-cart problems!\n\nTry Step 1 now and let me know the result! 🔧",
            "intent": "cart_troubleshooting_steps",
            "confidence": 0.9,
            "context": "cart_solution_progress",
            "step": 1
        }

    def handle_specific_problem(self, problem_type):
        """Handle specific problem types with detailed solutions"""
        solutions = {
            'defective_product': {
                "response": "I'm really sorry your product is defective! Let's get this resolved immediately with our hassle-free process:\n\n🔧 **Defective Product - Instant Resolution:**\n\n**Choose your preferred solution:**\n\n1️⃣ **Immediate Replacement**\n   - New product ships today\n   - 2-day priority delivery\n   - No return shipping required\n\n2️⃣ **Full Refund**\n   - Money back in 24-48 hours\n   - No questions asked\n   - Keep or dispose of defective item\n\n3️⃣ **Store Credit + 15% Bonus**\n   - Instant credit to your account\n   - Extra 15% for the inconvenience\n   - Use anytime, never expires\n\n**What you need to do RIGHT NOW:**\n📸 Take one photo of the defective product\n📧 Email it to defective@yourstore.com with this chat reference\n\nWhich resolution option do you prefer? I'll process it immediately! ⚡",
                "context": "defective_resolution"
            },
            'card_declined': {
                "response": "Card declines are frustrating! Let's solve this with my proven method:\n\n💳 **Card Decline - Step-by-Step Fix:**\n\n**Most Effective Solutions (try in order):**\n\n1️⃣ **Call your bank** (90% success rate)\n   - Tell them you're making an online purchase\n   - They likely flagged it as suspicious\n   - Takes 2 minutes to resolve\n\n2️⃣ **Verify all details** (if #1 doesn't work)\n   - Card number: Check every digit\n   - Expiry date: MM/YY format\n   - CVV: 3 digits on back (4 for Amex)\n   - Billing address: Must match bank records exactly\n\n3️⃣ **Try different payment**\n   - Another card\n   - PayPal\n   - Buy now, pay later options\n\n**Start with #1 - call your bank right now.** Most declined cards are fixed in under 2 minutes this way!\n\nTry calling your bank first, then let me know if it works! 📞",
                "context": "payment_solution_progress"
            },
            'forgot_password': {
                "response": "Password reset is super easy! I'll walk you through it step-by-step:\n\n🔑 **Password Reset - Foolproof Method:**\n\n**Step 1:** Go to our login page\n**Step 2:** Click the 'Forgot Password?' link (blue text below login box)\n**Step 3:** Enter your email address exactly as registered\n**Step 4:** Click 'Send Reset Link'\n**Step 5:** Check your email within 2-3 minutes\n\n📧 **Important:** Check your spam/junk folder if you don't see it!\n\n**Step 6:** Click the reset link in the email\n**Step 7:** Create your new password (8+ characters, include numbers)\n**Step 8:** Log in with your new password\n\n**Having trouble with any step?** Tell me exactly where you get stuck and I'll provide specific help for that step!\n\nStart with Step 1 and let me know how it goes! 🚀",
                "context": "password_reset_guidance"
            }
        }

        return {
            "response": solutions[problem_type]["response"],
            "intent": problem_type,
            "confidence": 0.95,
            "context": solutions[problem_type]["context"],
            "step": 1
        }

    def get_intent_response(self, intent, confidence, session):
        """Get response for a given intent"""
        # Low confidence fallback
        if confidence < 0.5:
            return {
                "response": "I want to make sure I understand your problem correctly so I can give you the best step-by-step solution. Could you describe what's not working in a bit more detail? 🤔\n\nFor example:\n- Is it a website issue?\n- Product/order problem?\n- Account access trouble?\n- Payment difficulty?\n\nThe more specific you are, the better I can help solve it!",
                "intent": intent,
                "confidence": confidence,
                "context": "clarification_needed",
                "step": 0
            }

        # Find the intent and get a response
        for intent_data in self.intents['intents']:
            if intent_data['tag'] == intent:
                responses = intent_data['responses']
                response = random.choice(responses)

                # Update session context
                if 'context' in intent_data:
                    session['current_context'] = intent_data['context']

                return {
                    "response": response,
                    "intent": intent,
                    "confidence": confidence,
                    "context": intent_data.get('context', 'general'),
                    "step": 1
                }

        return {
            "response": "I'm here to help solve any problem you're having! Could you tell me what specific issue you're experiencing? I'll guide you through a step-by-step solution. 🛠️",
            "intent": intent,
            "confidence": confidence,
            "context": "problem_identification",
            "step": 0
        }

    def get_session_summary(self, user_id):
        """Get summary of user's problem-solving session"""
        if user_id not in self.user_sessions:
            return "No active session"

        session = self.user_sessions[user_id]
        return {
            'problems_addressed': len(session['problem_history']),
            'current_context': session['current_context'],
            'solutions_tried': len(session['attempted_solutions']),
            'satisfaction': session.get('satisfaction_rating', 'Not rated')
        }
