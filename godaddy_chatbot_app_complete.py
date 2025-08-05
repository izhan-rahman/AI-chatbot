#!/usr/bin/env python3
"""
Alphabit - Advanced AI Problem-Solving Chatbot
Beautiful, modern interface for e-commerce customer support
"""

from flask import Flask, render_template, request, jsonify
from flask_cors import CORS
import numpy as np
import tensorflow as tf
import pickle
import json
import nltk
import random
from datetime import datetime
import re
import os

# Flask Web Application
app = Flask(__name__)
CORS(app)

class AlphabitChatbot:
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
                
            # Load intents JSON with UTF-8 encoding
            with open('data/intents.json', 'r', encoding='utf-8') as f:
                self.intents = json.load(f)
                
            print("✅ Alphabit AI Chatbot loaded successfully!")
            print(f"   Model: Advanced problem-solving AI")
            print(f"   Vocabulary: {len(self.words)} words")
            print(f"   Problem-solving intents: {len(self.classes)} classes")
                
        except Exception as e:
            print(f"❌ Error loading model: {e}")
            print("Please run 'python train_godaddy_chatbot.py' first to train the model.")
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
        Advanced AI progressive problem solving response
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
                "response": "I'm here to help you solve this problem! Could you describe what's not working? I'll guide you through a step-by-step solution. 🛠️",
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
            "response": f"Perfect! I've located order #{order_number}. Here's the real-time status:\n\n📦 **Shipping Update:**\n\n🚚 **Status**: In Transit\n📍 **Location**: Regional distribution center\n📅 **Expected Delivery**: Tomorrow by 6 PM\n🔄 **Last Scan**: 2 hours ago\n\n**Delay reason**: High shipping volume in your area.\n\n**Your Options:**\n\n1️⃣ **Wait for delivery** - Arriving tomorrow\n2️⃣ **Contact carrier** - Direct tracking support\n3️⃣ **Priority upgrade** - $5 for faster delivery\n4️⃣ **Full refund** - Instant processing\n\nWhich option works best for you? I can process any of these immediately! 📞",
            "intent": "order_status_found",
            "confidence": 0.95,
            "context": "shipping_resolution_options",
            "step": 2
        }
    
    def handle_solution_success(self):
        """Handle when a solution works"""
        return {
            "response": "🎉 **Excellent! Problem solved successfully!**\n\nI'm thrilled we got that working for you! This is exactly how intelligent problem-solving should work - systematic, step-by-step until we find the perfect solution.\n\n✅ **What we accomplished:**\n- Identified the root cause\n- Applied the optimal solution\n- Verified it's working perfectly\n\n💡 **Smart tip:** You now have the knowledge to handle similar issues in the future!\n\nIs there anything else I can help you with today? I'm here for any other challenges you might face! 😊",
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
                "response": f"No worries at all! I have multiple solutions ready. Let's try the next approach:\n\n🔄 **Solution #{session['problem_step'] + 1}:**\n\nSince the previous method didn't work, let's try:\n\n**For cart issues:** Switch to a different browser (Chrome, Firefox, Safari)\n**For payment issues:** Try an alternative payment method\n**For website issues:** Use incognito/private browsing mode\n\nThis often resolves underlying compatibility issues. Give this a try and let me know the result! If this doesn't work, I have more advanced solutions ready. 🛠️",
                "intent": "solution_progression",
                "confidence": 0.9,
                "context": "progressive_troubleshooting",
                "step": session['problem_step'] + 1
            }
        else:
            return {
                "response": "I can see this requires advanced troubleshooting. Let me connect you with our expert technical team:\n\n🎧 **Connecting to Expert Support:**\n\n📞 **Priority Line**: +1-800-TECH-EXPERT\n💬 **Instant Chat**: Connecting now...\n📧 **Email Support**: experts@yourstore.com\n\n**I've prepared a comprehensive case file including:**\n✅ All attempted solutions\n✅ Your specific symptoms\n✅ Device/browser diagnostics\n\n**Estimated wait time**: Under 60 seconds for expert support\n\nOur technical specialist will resolve this immediately! 🚀",
                "intent": "expert_escalation",
                "confidence": 1.0,
                "context": "human_escalation",
                "step": "escalated"
            }
    
    def handle_product_identification(self):
        """Handle product identification for cart issues"""
        return {
            "response": "Perfect! Let's get that product added to your cart with my proven method:\n\n🛠️ **Smart Cart Fix - Step by Step:**\n\n**Step 1: Cache Clearing**\n- Press Ctrl+Shift+Delete (Windows) or Cmd+Shift+Delete (Mac)\n- Select 'Cached images and files'\n- Click 'Clear data'\n- Refresh and try adding the product\n\n**Did this solve it?** If yes, fantastic! If not, just let me know and we'll move to Step 2.\n\n💡 **Why this works:** Outdated cached data often conflicts with current website code, causing cart malfunctions. Clearing it resolves 80% of add-to-cart issues!\n\nTry Step 1 now and report back! 🔧",
            "intent": "cart_troubleshooting_steps",
            "confidence": 0.9,
            "context": "cart_solution_progress",
            "step": 1
        }
    
    def handle_specific_problem(self, problem_type):
        """Handle specific problem types with detailed solutions"""
        solutions = {
            'defective_product': {
                "response": "I'm sorry your product is defective! Let's get this resolved with our premium service:\n\n🔧 **Defective Product - Premium Resolution:**\n\n**Choose your preferred solution:**\n\n1️⃣ **Express Replacement**\n   - New product ships within 2 hours\n   - Free overnight delivery\n   - No return shipping required\n\n2️⃣ **Instant Refund**\n   - Money back within 1 hour\n   - No questions asked policy\n   - Keep the defective item\n\n3️⃣ **Store Credit + 20% Bonus**\n   - Immediate account credit\n   - Extra 20% for the inconvenience\n   - Never expires, use anytime\n\n**Quick action needed:**\n📸 Take one photo of the defective product\n📧 Email it to support@yourstore.com with this chat ID\n\nWhich resolution do you prefer? I'll process it instantly! ⚡",
                "context": "defective_resolution"
            },
            'card_declined': {
                "response": "Card declines are frustrating! Let's solve this with my proven strategy:\n\n💳 **Card Decline - Smart Solution Path:**\n\n**Most effective approach (follow this order):**\n\n1️⃣ **Contact your bank** (95% success rate)\n   - Inform them of your online purchase attempt\n   - They likely flagged it for fraud protection\n   - Usually resolved in under 3 minutes\n\n2️⃣ **Verify all card details** (if step 1 doesn't work)\n   - Card number: Verify every single digit\n   - Expiry: Use MM/YY format exactly\n   - CVV: 3 digits on back (4 for American Express)\n   - Billing address: Must match bank records precisely\n\n3️⃣ **Alternative payment options**\n   - Different credit/debit card\n   - PayPal or digital wallet\n   - Buy now, pay later services\n\n**Start with step 1 - call your bank immediately.** Most declined transactions are resolved this way!\n\nTry contacting your bank first, then update me on the result! 📞",
                "context": "payment_solution_progress"
            },
            'forgot_password': {
                "response": "Password reset is simple! I'll guide you through the foolproof process:\n\n🔑 **Password Reset - Step-by-Step Guide:**\n\n**Step 1:** Navigate to our login page\n**Step 2:** Click 'Forgot Password?' (blue link below login)\n**Step 3:** Enter your registered email address\n**Step 4:** Click 'Send Reset Link'\n**Step 5:** Check your email within 2-3 minutes\n\n📧 **Important:** Don't forget to check your spam/junk folder!\n\n**Step 6:** Click the reset link in your email\n**Step 7:** Create your new secure password (8+ characters, include numbers)\n**Step 8:** Log in with your new credentials\n\n**Need help with any specific step?** Tell me exactly where you're stuck and I'll provide detailed assistance for that step!\n\nStart with Step 1 and keep me updated on your progress! 🚀",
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
                "response": "I want to ensure I understand your issue perfectly so I can provide the most effective solution. Could you provide a bit more detail about what's not working? 🤔\n\nFor example:\n- Website functionality issue?\n- Product or order concern?\n- Account access problem?\n- Payment processing difficulty?\n\nThe more specific you are, the better I can assist you!",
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
        
        # Default fallback
        return {
            "response": "I'm here to help solve any challenge you're facing! Could you describe the specific issue you're experiencing? I'll guide you through an intelligent, step-by-step solution. 🛠️",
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

# Initialize Alphabit AI chatbot
try:
    chatbot = AlphabitChatbot()
    app_ready = True
    print("✅ Alphabit AI Problem-Solving Assistant Ready!")
except Exception as e:
    print(f"❌ Failed to initialize Alphabit AI: {e}")
    print("Please run 'python train_godaddy_chatbot.py' first")
    app_ready = False

@app.route('/')
def home():
    """Main Alphabit AI chat interface"""
    if not app_ready:
        return "❌ Alphabit AI not ready. Please train the model first."

    return '''
    <!DOCTYPE html>
    <html>
    <head>
        <title>Alphabit - AI Problem Solver</title>
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap" rel="stylesheet">
        <style>
            * {
                margin: 0; padding: 0; box-sizing: border-box;
            }
            
            body { 
                font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif; 
                background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                min-height: 100vh; padding: 20px;
                color: #2d3748;
            }
            
            .chat-container { 
                max-width: 1000px; margin: 0 auto; 
                background: rgba(255,255,255,0.95); 
                border-radius: 24px; 
                box-shadow: 0 20px 60px rgba(0,0,0,0.15);
                backdrop-filter: blur(20px);
                overflow: hidden; 
                border: 1px solid rgba(255,255,255,0.2);
            }
            
            .chat-header { 
                background: linear-gradient(135deg, #4f46e5 0%, #7c3aed 100%); 
                color: white; padding: 32px; text-align: center; 
                position: relative; overflow: hidden;
            }
            
            .chat-header::before {
                content: '';
                position: absolute;
                top: 0; left: 0; right: 0; bottom: 0;
                background: url('data:image/svg+xml,<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 20"><defs><radialGradient id="a"><stop offset="20%" stop-color="%23ffffff" stop-opacity="0.1"/><stop offset="100%" stop-color="%23ffffff" stop-opacity="0"/></radialGradient></defs><rect width="100" height="20" fill="url(%23a)"/></svg>') repeat;
                opacity: 0.1;
            }
            
            .chat-header h1 { 
                margin: 0; font-size: 36px; font-weight: 700; 
                position: relative; z-index: 2;
                background: linear-gradient(45deg, #ffffff, #e0e7ff);
                -webkit-background-clip: text;
                -webkit-text-fill-color: transparent;
                background-clip: text;
            }
            
            .chat-header p { 
                margin: 12px 0 0 0; opacity: 0.9; font-size: 18px; 
                position: relative; z-index: 2; font-weight: 400;
            }

            .problem-examples {
                background: linear-gradient(135deg, #f8fafc 0%, #e2e8f0 100%);
                padding: 32px; border-bottom: 1px solid #e2e8f0;
            }
            
            .problem-examples h3 { 
                margin: 0 0 24px 0; color: #374151; text-align: center; 
                font-size: 20px; font-weight: 600;
            }
            
            .example-problems { 
                display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); 
                gap: 16px; max-width: 800px; margin: 0 auto;
            }
            
            .example-btn {
                background: linear-gradient(135deg, #3b82f6 0%, #1d4ed8 100%);
                color: white; border: none; 
                padding: 16px 24px; border-radius: 16px; cursor: pointer;
                font-size: 15px; font-weight: 500; transition: all 0.3s ease;
                box-shadow: 0 4px 12px rgba(59, 130, 246, 0.3);
                position: relative; overflow: hidden;
            }
            
            .example-btn::before {
                content: '';
                position: absolute; top: 0; left: -100%; width: 100%; height: 100%;
                background: linear-gradient(90deg, transparent, rgba(255,255,255,0.2), transparent);
                transition: left 0.5s;
            }
            
            .example-btn:hover::before {
                left: 100%;
            }
            
            .example-btn:hover { 
                transform: translateY(-2px) scale(1.02);
                box-shadow: 0 8px 24px rgba(59, 130, 246, 0.4);
            }

            .chat-messages { 
                height: 500px; overflow-y: auto; padding: 32px; 
                background: linear-gradient(135deg, #fefefe 0%, #f9fafb 100%);
                scroll-behavior: smooth;
            }
            
            .message { 
                margin-bottom: 24px; padding: 20px 24px; 
                border-radius: 20px; max-width: 80%; 
                line-height: 1.6; font-size: 15px;
                animation: fadeInUp 0.3s ease;
            }
            
            @keyframes fadeInUp {
                from { opacity: 0; transform: translateY(20px); }
                to { opacity: 1; transform: translateY(0); }
            }
            
            .user-message { 
                background: linear-gradient(135deg, #3b82f6 0%, #1d4ed8 100%);
                color: white; margin-left: auto; text-align: right; 
                box-shadow: 0 4px 16px rgba(59, 130, 246, 0.3);
            }
            
            .bot-message { 
                background: white; 
                border: 1px solid #e5e7eb;
                box-shadow: 0 4px 16px rgba(0,0,0,0.08);
                position: relative;
            }
            
            .bot-message::before {
                content: '';
                position: absolute; left: -8px; top: 20px;
                width: 0; height: 0;
                border-top: 8px solid transparent;
                border-bottom: 8px solid transparent;
                border-right: 8px solid white;
            }
            
            .message-header { 
                font-weight: 600; margin-bottom: 12px; 
                display: flex; align-items: center; gap: 8px;
            }
            
            .user-message .message-header { color: rgba(255,255,255,0.9); }
            .bot-message .message-header { color: #4f46e5; }

            .chat-input { 
                display: flex; padding: 32px; gap: 16px;
                background: linear-gradient(135deg, #ffffff 0%, #f8fafc 100%);
                border-top: 1px solid #e5e7eb; 
            }
            
            .chat-input input { 
                flex: 1; padding: 18px 24px; 
                border: 2px solid #e5e7eb; 
                border-radius: 20px; outline: none;
                font-size: 16px; font-family: inherit;
                transition: all 0.3s ease;
                background: white;
            }
            
            .chat-input input:focus { 
                border-color: #4f46e5; 
                box-shadow: 0 0 0 3px rgba(79, 70, 229, 0.1);
            }
            
            .chat-input button { 
                padding: 18px 32px; 
                background: linear-gradient(135deg, #4f46e5 0%, #7c3aed 100%);
                color: white; border: none; border-radius: 20px; cursor: pointer;
                font-size: 16px; font-weight: 600; 
                transition: all 0.3s ease;
                box-shadow: 0 4px 16px rgba(79, 70, 229, 0.3);
            }
            
            .chat-input button:hover { 
                transform: translateY(-2px);
                box-shadow: 0 8px 24px rgba(79, 70, 229, 0.4);
            }

            .problem-info { 
                background: linear-gradient(135deg, #dbeafe 0%, #bfdbfe 100%);
                padding: 16px 20px; border-radius: 12px; margin-top: 16px; 
                border-left: 4px solid #3b82f6; font-size: 14px;
            }
            
            .step-info { 
                background: linear-gradient(135deg, #fef3c7 0%, #fde68a 100%);
                padding: 16px 20px; border-radius: 12px; margin-top: 16px;
                border-left: 4px solid #f59e0b; font-size: 14px;
            }
            
            .typing { 
                color: #6b7280; font-style: italic; 
                animation: pulse 1.5s ease-in-out infinite alternate;
            }
            
            @keyframes pulse {
                from { opacity: 0.6; }
                to { opacity: 1; }
            }

            .chat-messages::-webkit-scrollbar { width: 8px; }
            .chat-messages::-webkit-scrollbar-track { 
                background: #f1f5f9; border-radius: 4px; 
            }
            .chat-messages::-webkit-scrollbar-thumb { 
                background: linear-gradient(135deg, #cbd5e1, #94a3b8);
                border-radius: 4px; 
            }
            .chat-messages::-webkit-scrollbar-thumb:hover {
                background: linear-gradient(135deg, #94a3b8, #64748b);
            }

            @media (max-width: 768px) {
                body { padding: 10px; }
                .chat-container { border-radius: 16px; }
                .chat-header { padding: 24px 20px; }
                .chat-header h1 { font-size: 28px; }
                .problem-examples { padding: 24px 20px; }
                .example-problems { grid-template-columns: 1fr 1fr; gap: 12px; }
                .example-btn { padding: 12px 16px; font-size: 14px; }
                .chat-messages { height: 400px; padding: 20px; }
                .chat-input { padding: 20px; }
                .message { max-width: 90%; }
            }
        </style>
    </head>
    <body>
        <div class="chat-container">
            <div class="chat-header">
                <h1>🔮 Alphabit AI</h1>
                <p>Intelligent problem-solving assistant for all your needs</p>
            </div>

            <div class="problem-examples">
                <h3>✨ Try these common scenarios:</h3>
                <div class="example-problems">
                    <button class="example-btn" onclick="sendExampleMessage('My order hasn\\'t arrived yet')">📦 Missing Order</button>
                    <button class="example-btn" onclick="sendExampleMessage('Can\\'t add items to cart')">🛒 Cart Issues</button>
                    <button class="example-btn" onclick="sendExampleMessage('My payment was declined')">💳 Payment Failed</button>
                    <button class="example-btn" onclick="sendExampleMessage('Website not loading properly')">🌐 Site Problems</button>
                    <button class="example-btn" onclick="sendExampleMessage('Want to return a defective product')">🔄 Returns</button>
                    <button class="example-btn" onclick="sendExampleMessage('Forgot my account password')">🔑 Password Help</button>
                </div>
            </div>

            <div class="chat-messages" id="chatMessages">
                <div class="message bot-message">
                    <div class="message-header">🤖 Alphabit AI Assistant</div>
                    <div>Welcome! I'm Alphabit, your intelligent problem-solving companion. I use advanced AI to guide you through solutions step-by-step.
                    <br><br>🔮 <strong>What I can do:</strong>
                    <br>• Analyze your problems with AI precision
                    <br>• Provide smart, step-by-step solutions
                    <br>• Learn from each interaction to help you better
                    <br>• Connect you to experts when needed
                    <br><br>What challenge can I help you solve today? Be as specific as possible! ✨</div>
                </div>
            </div>

            <div class="chat-input">
                <input type="text" id="messageInput" placeholder="Describe your problem in detail (e.g., 'My order #12345 is delayed' or 'Can't complete checkout')..." 
                       onkeypress="handleKeyPress(event)">
                <button onclick="sendMessage()">🚀 Solve</button>
            </div>
        </div>

        <script>
            let currentStep = 0;
            let currentProblem = '';

            function addMessage(message, isUser = false, intent = '', confidence = '', context = '', step = 0) {
                const messagesDiv = document.getElementById('chatMessages');
                const messageDiv = document.createElement('div');
                messageDiv.className = `message ${isUser ? 'user-message' : 'bot-message'}`;

                let content = `<div class="message-header">${isUser ? '👤 You' : '🤖 Alphabit AI'}</div>`;
                content += `<div>${message}</div>`;

                if (!isUser && intent && context !== 'general') {
                    let contextInfo = '';
                    if (step > 0) {
                        contextInfo += `<div class="step-info">📋 <strong>Step ${step}</strong> | Problem: ${intent.replace('_', ' ').toUpperCase()}</div>`;
                    }
                    if (confidence) {
                        contextInfo += `<div class="problem-info">🎯 AI Confidence: ${(confidence * 100).toFixed(0)}% | Context: ${context.replace('_', ' ')}</div>`;
                    }
                    content += contextInfo;
                }

                messageDiv.innerHTML = content;
                messagesDiv.appendChild(messageDiv);
                messagesDiv.scrollTop = messagesDiv.scrollHeight;
            }

            function sendExampleMessage(message) {
                document.getElementById('messageInput').value = message;
                sendMessage();
            }

            function sendMessage() {
                const input = document.getElementById('messageInput');
                const message = input.value.trim();

                if (!message) return;

                addMessage(message, true);
                input.value = '';

                const typingDiv = document.createElement('div');
                typingDiv.className = 'message bot-message typing';
                typingDiv.innerHTML = '<div class="message-header">🤖 Alphabit AI</div><div class="typing">🔮 Analyzing your problem with advanced AI algorithms...</div>';
                document.getElementById('chatMessages').appendChild(typingDiv);

                fetch('/chat', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ message: message })
                })
                .then(response => response.json())
                .then(data => {
                    typingDiv.remove();

                    if (data.error) {
                        addMessage(`🚨 System Error: ${data.error}\\n\\nLet me connect you with our technical experts immediately!`, false);
                    } else {
                        addMessage(data.response, false, data.intent, data.confidence, data.context, data.step);
                        currentStep = data.step || 0;
                        currentProblem = data.intent || '';
                    }
                })
                .catch(error => {
                    typingDiv.remove();
                    addMessage('🚨 Connection Error: Unable to reach Alphabit AI system. Please try again or contact support.', false);
                    console.error('Error:', error);
                });
            }

            function handleKeyPress(event) {
                if (event.key === 'Enter') {
                    sendMessage();
                }
            }

            document.getElementById('messageInput').focus();

            setTimeout(() => {
                addMessage("💡 <strong>Pro Tip:</strong> The more specific you are about your problem, the better I can help! Try including details like order numbers, error messages, or exact steps you took. My AI works best with detailed information! 🎯", false);
            }, 3000);
        </script>
    </body>
    </html>
    '''

@app.route('/chat', methods=['POST'])
def chat():
    """Handle chat messages with Alphabit AI problem solving"""
    if not app_ready:
        return jsonify({'error': 'Alphabit AI system not initialized'})

    try:
        user_message = request.json['message']
        user_id = request.json.get('user_id', 'anonymous')

        result = chatbot.get_progressive_response(user_message, user_id)

        return jsonify({
            'response': result['response'],
            'intent': result['intent'],
            'confidence': result['confidence'],
            'context': result.get('context', 'general'),
            'step': result.get('step', 0),
            'status': 'success'
        })

    except Exception as e:
        return jsonify({
            'error': str(e),
            'response': '🚨 I encountered a system error while analyzing your problem. Let me connect you with our technical team immediately!',
            'status': 'error'
        })

@app.route('/session/<user_id>')
def get_session(user_id):
    """Get user's problem-solving session summary"""
    if not app_ready:
        return jsonify({'error': 'System not ready'})

    try:
        summary = chatbot.get_session_summary(user_id)
        return jsonify(summary)
    except Exception as e:
        return jsonify({'error': str(e)})

if __name__ == '__main__':
    if app_ready:
        print("\n" + "="*60)
        print("🔮 Alphabit AI Problem-Solving Assistant Starting...")
        print("🌐 Open your browser: http://localhost:5000")
        print("✨ Advanced AI ready to solve problems intelligently!")
        print("="*60)
        print("\n💡 Try these example problems:")
        print("   • 'My order hasn't arrived'")
        print("   • 'Can't add to cart'") 
        print("   • 'Payment declined'")
        print("   • 'Website not working'")
        print("   • 'Want to return item'")
        print("\n🚀 Alphabit AI will guide users with intelligent solutions!")
        app.run(debug=True, port=5000)
    else:
        print("❌ Cannot start - Alphabit AI system not initialized")
        print("🔧 Please run training first")