# main.py
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from typing import Dict, List
import json
import joblib
import numpy as np
from sign_processor import SignProcessor # IMPORT THE NEW CLASS

app = FastAPI()

# LOAD THE MODEL
# Ensure sign_model.pkl is in the same directory
try:
    model = joblib.load("sign_model.pkl")
    print("✅ Sign language model loaded successfully.")
except FileNotFoundError:
    print("❌ ERROR: sign_model.pkl not found. Sign language recognition will not work.")
    model = None
except Exception as e:
    print(f"❌ ERROR loading model: {e}")
    model = None

# This manager now handles multiple rooms AND sign processing states
class ConnectionManager:
    def __init__(self):
        self.rooms: Dict[str, List[WebSocket]] = {}
        # Store a sign processor for each connection
        self.sign_processors: Dict[WebSocket, SignProcessor] = {}

    async def connect(self, websocket: WebSocket, room_id: str):
        await websocket.accept()
        if room_id not in self.rooms:
            self.rooms[room_id] = []
        self.rooms[room_id].append(websocket)
        
        # Create a stateful processor for this user
        self.sign_processors[websocket] = SignProcessor()
        
        # Notify others
        await self.broadcast(json.dumps({'type': 'user_joined'}), room_id, websocket)


    def disconnect(self, websocket: WebSocket, room_id: str):
        if room_id in self.rooms:
            self.rooms[room_id].remove(websocket)
            if not self.rooms[room_id]:
                del self.rooms[room_id]
        
        # Clean up the processor
        if websocket in self.sign_processors:
            del self.sign_processors[websocket]

    # Broadcast a message to all clients in a specific room *except* the sender
    async def broadcast(self, message: str, room_id: str, sender: WebSocket):
         if room_id in self.rooms:
            for connection in self.rooms[room_id]:
                if connection != sender:
                    await connection.send_text(message)

    # New function to broadcast to *everyone* in the room
    async def broadcast_to_all(self, message: str, room_id: str):
         if room_id in self.rooms:
            for connection in self.rooms[room_id]:
                await connection.send_text(message)

manager = ConnectionManager()

@app.get("/")
async def read_root():
    return FileResponse('index.html')

# The websocket endpoint now includes the room_id
@app.websocket("/ws/{room_id}")
async def websocket_endpoint(websocket: WebSocket, room_id: str):
    await manager.connect(websocket, room_id)
    try:
        while True:
            data = await websocket.receive_text()
            
            try:
                message = json.loads(data)
                msg_type = message.get('type')

                if msg_type == 'sign_features' and model:
                    processor = manager.sign_processors.get(websocket)
                    if not processor: continue

                    features = message.get('data', [])
                    
                    # ✅ FIX: Default to "NONE" if no features are sent
                    prediction_str = "NONE" 
                    
                    if features: # Only predict if hands are present
                        # Pad to 126 features
                        padded_features = features
                        while len(padded_features) < 126:
                            padded_features.append(0.0)
                        
                        # Get prediction from model
                        prediction_str = model.predict([padded_features[:126]])[0] 
                    
                    # Process logic (handles "NONE", "DEL", "OK", etc.)
                    caption_update = processor.process_prediction(prediction_str)
                    
                    if caption_update:
                        # 1. Check if there's a final sentence to broadcast to OTHERS
                        final_sentence = caption_update.get('final_sentence')
                        
                        if final_sentence:
                            # Create a new, lean message just for remote users
                            final_msg_for_others = {
                                "type": "sign_caption",
                                "final_sentence": final_sentence
                            }
                            # Broadcast this to everyone *except* the sender
                            await manager.broadcast(json.dumps(final_msg_for_others), room_id, websocket)

                        # 2. Send the *full* update (letter, word, AND final_sentence)
                        #    back to the person who is signing so they see their own feedback.
                        await websocket.send_text(json.dumps(caption_update))

                elif msg_type in ['offer', 'answer', 'candidate', 'caption', 'ready']:
                    # Relay standard WebRTC/speech messages
                    await manager.broadcast(data, room_id, websocket)

            except json.JSONDecodeError:
                print(f"Received non-JSON message: {data}")
            
    except WebSocketDisconnect:
        manager.disconnect(websocket, room_id)
        print(f"Client disconnected from room {room_id}")

        # uvicorn main:app --reload
        # " .\cloudflared-windows-amd64.exe tunnel --url http://localhost:8000 "

        # uvicorn main:app --reload 