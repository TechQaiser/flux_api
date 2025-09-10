# ===== setup.sh - Main installation script =====
#!/bin/bash
echo "🚀 Starting Flux API deployment on Vast.ai..."

# Update system
apt-get update
apt-get install -y python3-pip git wget curl

# Install Python packages
pip3 install torch torchvision --index-url https://download.pytorch.org/whl/cu118
pip3 install diffusers==0.24.0 transformers accelerate
pip3 install flask flask-cors pillow requests
pip3 install xformers --index-url https://download.pytorch.org/whl/cu118

# Create project directory
mkdir -p /workspace/flux-api
cd /workspace/flux-api

# Download the API files (we'll upload these)
echo "📁 Setting up project structure..."
mkdir -p static/generated logs

# Create the main API file
cat > app.py << 'EOF'
from flask import Flask, request, jsonify
from flask_cors import CORS
import torch
from diffusers import FluxPipeline
import base64
import io
import os
import time
import logging
from PIL import Image
from datetime import datetime

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('logs/api.log'),
        logging.StreamHandler()
    ]
)

app = Flask(__name__)
CORS(app)

class FluxAPI:
    def __init__(self):
        self.pipe = None
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model_loaded = False
        self.generation_count = 0
        
        os.makedirs("static/generated", exist_ok=True)
        os.makedirs("logs", exist_ok=True)
        
        logging.info(f"Initializing Flux API on device: {self.device}")
        self.load_model()
    
    def load_model(self):
        try:
            logging.info("Loading Flux model...")
            
            self.pipe = FluxPipeline.from_pretrained(
                "black-forest-labs/FLUX.1-dev",
                torch_dtype=torch.float16,
                device_map="auto"
            )
            
            self.pipe.enable_attention_slicing()
            self.pipe.enable_vae_slicing()
            
            try:
                self.pipe.enable_xformers_memory_efficient_attention()
                logging.info("XFormers enabled")
            except:
                logging.warning("XFormers not available")
            
            self.model_loaded = True
            logging.info("Flux model loaded successfully!")
            
        except Exception as e:
            logging.error(f"Error loading model: {str(e)}")
            raise e
    
    def generate_image(self, prompt, width=1024, height=1024, num_inference_steps=20, guidance_scale=3.5):
        if not self.model_loaded:
            raise Exception("Model not loaded")
        
        try:
            start_time = time.time()
            
            with torch.no_grad():
                result = self.pipe(
                    prompt=prompt,
                    height=height,
                    width=width,
                    num_inference_steps=num_inference_steps,
                    guidance_scale=guidance_scale,
                    generator=torch.Generator(device=self.device).manual_seed(int(time.time()))
                )
            
            image = result.images[0]
            generation_time = time.time() - start_time
            
            self.generation_count += 1
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"flux_{timestamp}_{self.generation_count}.png"
            filepath = os.path.join("static/generated", filename)
            image.save(filepath)
            
            img_buffer = io.BytesIO()
            image.save(img_buffer, format='PNG')
            img_base64 = base64.b64encode(img_buffer.getvalue()).decode()
            
            logging.info(f"Generated in {generation_time:.2f}s: {prompt[:50]}...")
            
            return {
                "success": True,
                "image_base64": img_base64,
                "filename": filename,
                "generation_time": round(generation_time, 2),
                "prompt": prompt,
                "settings": {
                    "width": width,
                    "height": height,
                    "steps": num_inference_steps,
                    "guidance": guidance_scale
                }
            }
            
        except Exception as e:
            logging.error(f"Error: {str(e)}")
            return {"success": False, "error": str(e)}

# Initialize API
flux_api = FluxAPI()

@app.route('/', methods=['GET'])
def home():
    return jsonify({
        "status": "Flux API Running on Vast.ai",
        "model_loaded": flux_api.model_loaded,
        "device": flux_api.device,
        "generations_count": flux_api.generation_count,
        "endpoints": {
            "/generate": "POST - Generate image",
            "/status": "GET - API status",
            "/health": "GET - Health check"
        }
    })

@app.route('/generate', methods=['POST'])
def generate():
    try:
        data = request.get_json()
        
        if not data or 'prompt' not in data:
            return jsonify({
                "success": False,
                "error": "Missing 'prompt'"
            }), 400
        
        prompt = data['prompt']
        width = data.get('width', 1024)
        height = data.get('height', 1024)
        steps = data.get('steps', 20)
        guidance = data.get('guidance_scale', 3.5)
        
        if len(prompt.strip()) == 0:
            return jsonify({
                "success": False,
                "error": "Prompt cannot be empty"
            }), 400
        
        result = flux_api.generate_image(
            prompt=prompt,
            width=width,
            height=height,
            num_inference_steps=steps,
            guidance_scale=guidance
        )
        
        return jsonify(result)
            
    except Exception as e:
        logging.error(f"API Error: {str(e)}")
        return jsonify({
            "success": False,
            "error": "Internal server error"
        }), 500

@app.route('/status', methods=['GET'])
def status():
    gpu_info = {}
    if torch.cuda.is_available():
        gpu_info = {
            "gpu_available": True,
            "gpu_name": torch.cuda.get_device_name(0),
            "gpu_memory_total": f"{torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB",
            "gpu_memory_allocated": f"{torch.cuda.memory_allocated(0) / 1024**3:.1f} GB"
        }
    
    return jsonify({
        "api_status": "running",
        "model_loaded": flux_api.model_loaded,
        "device": flux_api.device,
        "generations_completed": flux_api.generation_count,
        **gpu_info
    })

@app.route('/health', methods=['GET'])
def health():
    return jsonify({
        "status": "healthy",
        "model_ready": flux_api.model_loaded
    })

if __name__ == '__main__':
    print("🚀 Starting Flux API on Vast.ai...")
    print(f"📱 Device: {flux_api.device}")
    print(f"🤖 Model Loaded: {flux_api.model_loaded}")
    app.run(host='0.0.0.0', port=5000, debug=False)
EOF

# Create startup script
cat > start.sh << 'EOF'
#!/bin/bash
cd /workspace/flux-api
echo "🚀 Starting Flux API server..."
python3 app.py
EOF

chmod +x start.sh

# Create requirements file
cat > requirements.txt << 'EOF'
torch>=2.0.0
torchvision>=0.15.0
diffusers>=0.24.0
transformers>=4.35.0
accelerate>=0.24.0
flask>=2.3.0
flask-cors>=4.0.0
pillow>=10.0.0
xformers>=0.0.22
requests>=2.31.0
EOF

echo "✅ Setup completed! Ready to start API."
echo "🌐 API will be available on port 5000"
echo "🔗 Access via: http://[VAST_IP]:5000"

# ===== monitor.sh - System monitoring =====
#!/bin/bash
echo "📊 System Monitoring Dashboard"
echo "=============================="

while true; do
    clear
    echo "🕐 $(date)"
    echo "=============================="
    
    # GPU Status
    echo "🎮 GPU Status:"
    nvidia-smi --query-gpu=name,memory.total,memory.used,utilization.gpu --format=csv,noheader,nounits
    echo ""
    
    # System Resources
    echo "💾 System Resources:"
    echo "CPU Usage: $(top -bn1 | grep "Cpu(s)" | awk '{print $2}' | cut -d'%' -f1)%"
    echo "RAM Usage: $(free -h | awk 'NR==2{printf "%.1f%%", $3*100/$2}')"
    echo "Disk Usage: $(df -h / | awk 'NR==2{print $5}')"
    echo ""
    
    # API Status
    echo "🌐 API Status:"
    if curl -s http://localhost:5000/health > /dev/null; then
        echo "✅ API is running"
        # Get generation count
        COUNT=$(curl -s http://localhost:5000/status | grep -o '"generations_completed":[0-9]*' | cut -d':' -f2)
        echo "🎨 Images generated: ${COUNT:-0}"
    else
        echo "❌ API is down"
    fi
    
    echo ""
    echo "Press Ctrl+C to exit monitoring"
    sleep 10
done
EOF
