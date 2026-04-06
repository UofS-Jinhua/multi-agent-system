"""
Multi-Agent Server Launcher
Starts multiple LLM server instances in parallel on different ports
"""

import subprocess
import time
import sys
import os
from typing import List, Dict
from dotenv import load_dotenv

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Support both conventional .env and a user-provided .venv config file.
for env_filename in (".env", ".venv"):
    env_path = os.path.join(BASE_DIR, env_filename)
    if os.path.isfile(env_path):
        load_dotenv(env_path, override=True)


def _env_int(name: str, default: int) -> int:
    value = os.getenv(name)
    if value is None:
        return default
    try:
        return int(value)
    except ValueError:
        print(f"[WARNING] Invalid integer for {name}: {value!r}. Using default {default}.")
        return default


def _env_str(name: str, default: str) -> str:
    value = os.getenv(name)
    return value if value else default

class ServerConfig:
    def __init__(
        self,
        name: str,
        model_path: str,
        port: int,
        system_prompt: str = None,
        gpu_id: int = None,
        n_ctx: int = 4096,
        n_batch: int = 256,
        n_gpu_layers: int = -1,
        n_threads: int = 8
    ):
        self.name = name
        self.model_path = model_path
        self.port = port
        self.system_prompt = system_prompt
        self.gpu_id = gpu_id
        self.n_ctx = n_ctx
        self.n_batch = n_batch
        self.n_gpu_layers = n_gpu_layers
        self.n_threads = n_threads
    
    def to_dict(self):
        return {
            "name": self.name,
            "model": self.model_path,
            "port": self.port,
            "system_prompt": self.system_prompt,
            "gpu_id": self.gpu_id,
            "n_ctx": self.n_ctx,
            "n_batch": self.n_batch,
            "n_gpu_layers": self.n_gpu_layers,
            "n_threads": self.n_threads
        }

class MultiAgentLauncher:
    def __init__(self):
        self.processes: List[subprocess.Popen] = []
        self.servers: List[ServerConfig] = []
        self.gpu_count = self._detect_gpu_count()

    def _detect_gpu_count(self) -> int:
        """Best-effort GPU count detection"""
        try:
            output = subprocess.check_output(["nvidia-smi", "-L"], text=True, timeout=5)
            lines = [line for line in output.splitlines() if line.strip().startswith("GPU")]
            return len(lines)
        except Exception:
            return 0
    
    def add_server(
        self,
        name: str,
        model_path: str,
        port: int,
        system_prompt: str = None,
        gpu_id: int = None,
        n_ctx: int = 4096,
        n_batch: int = 256,
        n_gpu_layers: int = -1,
        n_threads: int = 8
    ):
        """Add a server configuration"""
        if not os.path.exists(model_path):
            print(f"[WARNING] Model file not found: {model_path}")
            return False
        
        server = ServerConfig(
            name,
            model_path,
            port,
            system_prompt,
            gpu_id,
            n_ctx,
            n_batch,
            n_gpu_layers,
            n_threads
        )
        self.servers.append(server)
        print(f"[OK] Added server: {name} on port {port}")
        if system_prompt:
            preview = system_prompt[:60] + "..." if len(system_prompt) > 60 else system_prompt
            print(f"     System prompt: {preview}")
        print(f"     Runtime: n_ctx={n_ctx}, n_batch={n_batch}, n_gpu_layers={n_gpu_layers}, n_threads={n_threads}")
        if gpu_id is not None:
            print(f"     GPU: {gpu_id}")
        return True
    
    def start_all(self):
        """Start all configured servers"""
        if not self.servers:
            print("No servers configured!")
            return
        
        print("\n" + "=" * 60)
        print("Starting Multi-Agent System")
        print("=" * 60)
        
        for server in self.servers:
            self._start_server(server)
            time.sleep(2)  # Give each server time to initialize
        
        # Start API Gateway
        self._start_gateway()
        
        print("\n" + "=" * 60)
        print(f"[OK] System started successfully!")
        print("=" * 60)
        self._print_status()
        
        print("\nPress Ctrl+C to stop all servers...")
        
        try:
            # Keep main process running
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            print("\n\nShutting down all servers...")
            self.stop_all()
    
    def _start_server(self, server: ServerConfig):
        """Start a single server instance"""
        python_exe = sys.executable
        cmd = [
            python_exe,
            "server_llamacpp.py",
            "--model", server.model_path,
            "--port", str(server.port),
            "--n-ctx", str(server.n_ctx),
            "--n-batch", str(server.n_batch),
            "--n-gpu-layers", str(server.n_gpu_layers),
            "--n-threads", str(server.n_threads)
        ]
        
        if server.system_prompt:
            cmd.extend(["--system-prompt", server.system_prompt])
        
        print(f"\n[{server.name}] Starting on port {server.port}...")
        print(f"  Model: {server.model_path}")
        if server.system_prompt:
            preview = server.system_prompt[:60] + "..." if len(server.system_prompt) > 60 else server.system_prompt
            print(f"  System: {preview}")
        
        # Set up environment with proper library paths (Linux-specific fix for GLIBCXX conflicts)
        env = os.environ.copy()
        # Prepend system lib paths before anaconda's to avoid GLIBCXX version conflicts
        ld_library_path = "/usr/lib/x86_64-linux-gnu:/lib/x86_64-linux-gnu"
        if "CUDA_HOME" in env or os.path.exists("/usr/local/cuda-12.5"):
            cuda_path = env.get("CUDA_HOME", "/usr/local/cuda-12.5")
            ld_library_path = f"{cuda_path}/lib64:{ld_library_path}"
        if "LD_LIBRARY_PATH" in env:
            # Filter out anaconda lib paths to avoid version conflicts
            existing_paths = [p for p in env["LD_LIBRARY_PATH"].split(":") if "anaconda" not in p and p]
            if existing_paths:
                ld_library_path = ld_library_path + ":" + ":".join(existing_paths)
        env["LD_LIBRARY_PATH"] = ld_library_path
        if server.gpu_id is not None:
            env["CUDA_VISIBLE_DEVICES"] = str(server.gpu_id)
            print(f"  CUDA_VISIBLE_DEVICES={env['CUDA_VISIBLE_DEVICES']}")
        
        # Start process WITHOUT creating new console to see errors
        process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,  # Redirect stderr to stdout
            universal_newlines=True,
            bufsize=1,
            env=env
        )
        
        self.processes.append(process)
        
        # Read initial output to check for errors
        print(f"  Waiting for startup...")
        startup_lines = []
        for _ in range(20):  # Read first 20 lines
            try:
                line = process.stdout.readline()
                if line:
                    startup_lines.append(line.strip())
                    if "Error" in line or "error" in line or "Traceback" in line:
                        print(f"  [WARNING] Error detected: {line.strip()}")
                    elif "Model loaded successfully" in line or "Application startup complete" in line:
                        print(f"  [OK] Server started successfully")
                        break
            except:
                break
            
            # Check if process died
            if process.poll() is not None:
                print(f"  [ERROR] Server process terminated unexpectedly!")
                print(f"  Output:")
                for line in startup_lines:
                    print(f"    {line}")
                return
        
        # Start background thread to continue reading output
        import threading
        def read_output():
            for line in process.stdout:
                if line.strip():
                    print(f"  [{server.name}] {line.strip()}")
        
        thread = threading.Thread(target=read_output, daemon=True)
        thread.start()
    
    def _start_gateway(self):
        """Start the API Gateway"""
        print(f"\n[Gateway] Starting API Gateway on port 8080...")
        cmd = [sys.executable, "api_gateway.py"]
        
        process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            universal_newlines=True,
            bufsize=1
        )
        
        self.processes.append(process)
        
        # Start background thread to read output
        import threading
        def read_output():
            for line in process.stdout:
                if line.strip():
                    print(f"  [Gateway] {line.strip()}")
        
        thread = threading.Thread(target=read_output, daemon=True)
        thread.start()
        
        # Wait a bit for it to start
        time.sleep(2)

    def stop_all(self):
        """Stop all running servers"""
        for i, process in enumerate(self.processes):
            if process.poll() is None:  # Still running
                print(f"Stopping server {i+1}...")
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
        
        print("All servers stopped.")
    
    def _print_status(self):
        """Print server status information"""
        print("\n" + "-" * 60)
        print("Server Status:")
        print("-" * 60)
        
        print(f"  [API Gateway]")
        print(f"    URL: http://localhost:8080/ask")
        print(f"    Docs: http://localhost:8080/docs")
        print()
        
        for server in self.servers:
            print(f"  [{server.name}]")
            print(f"    URL: http://localhost:{server.port}")
            print(f"    API: http://localhost:{server.port}/v1/chat/completions")
            print(f"    Docs: http://localhost:{server.port}/docs")
            print()

def main():
    launcher = MultiAgentLauncher()
    print(f"[Launcher] Detected GPUs: {launcher.gpu_count}")

    classifier_model_path = _env_str("AGENT_CLASSIFIER_MODEL_PATH", "./models/classifier_model_q4_k_m.gguf")
    classifier_port = _env_int("AGENT_CLASSIFIER_PORT", 7999)
    classifier_n_ctx = _env_int("AGENT_CLASSIFIER_N_CTX", 40960)
    classifier_n_batch = _env_int("AGENT_CLASSIFIER_N_BATCH", 256)

    math_model_path = _env_str("AGENT_MATH_MODEL_PATH", "./models/Qwen3-8B-Q4_K_M.gguf")
    math_port = _env_int("AGENT_MATH_PORT", 8000)
    math_n_ctx = _env_int("AGENT_MATH_N_CTX", 20480)
    math_n_batch = _env_int("AGENT_MATH_N_BATCH", 256)

    physics_model_path = _env_str("AGENT_PHYSICS_MODEL_PATH", "./models/Qwen3-8B-Q4_K_M.gguf")
    physics_port = _env_int("AGENT_PHYSICS_PORT", 8002)
    physics_n_ctx = _env_int("AGENT_PHYSICS_N_CTX", 20480)
    physics_n_batch = _env_int("AGENT_PHYSICS_N_BATCH", 256)

    teacher_model_path = _env_str("AGENT_TEACHER_MODEL_PATH", "./models/Qwen3-30B-A3B-Instruct-2507-Q4_K_M.gguf")
    teacher_port = _env_int("AGENT_TEACHER_PORT", 8004)
    teacher_n_ctx = _env_int("AGENT_TEACHER_N_CTX", 20480)
    teacher_n_batch = _env_int("AGENT_TEACHER_N_BATCH", 256)

    # ============================================================
    # CUDA device assignment (single place to edit)
    # Use zero-based GPU IDs (0, 1, 2, ...).
    # Use -1 to avoid setting CUDA_VISIBLE_DEVICES for that agent.
    # You can also override from .env with AGENT_*_GPU values.
    # ============================================================
    agent_gpu_map = {
        "Classifier": _env_int("AGENT_CLASSIFIER_GPU", 0 if launcher.gpu_count > 0 else -1),
        "Math-Expert": _env_int("AGENT_MATH_GPU", 0 if launcher.gpu_count > 0 else -1),
        "Physics-Expert": _env_int("AGENT_PHYSICS_GPU", 2 if launcher.gpu_count > 0 else -1),
        "Teacher": _env_int("AGENT_TEACHER_GPU", 1 if launcher.gpu_count > 1 else (0 if launcher.gpu_count > 0 else -1)),
    }

    def resolve_gpu(agent_name: str):
        gpu_id = agent_gpu_map.get(agent_name, -1)
        if gpu_id < 0 or launcher.gpu_count == 0:
            return None
        if gpu_id >= launcher.gpu_count:
            fallback_gpu = 0 if launcher.gpu_count > 0 else None
            print(
                f"[WARNING] {agent_name} requested GPU {gpu_id}, "
                f"but only {launcher.gpu_count} GPU(s) detected. "
                f"Using {fallback_gpu}."
            )
            return fallback_gpu
        return gpu_id
    
    # ============================================================
    # Configure your agents here
    # ============================================================

    # Add Classifier Agent (lightweight model for routing only)
    launcher.add_server(
        name="Classifier",
        model_path=classifier_model_path,
        port=classifier_port,
        system_prompt="You are a question classifier. Analyze questions and determine their domain (mathematics, physics, programming, etc.). Always respond with valid JSON only.",
        gpu_id=resolve_gpu("Classifier"),
        n_ctx=classifier_n_ctx,
        n_batch=classifier_n_batch
    )
    
    # Add Math Expert Agent (8B model)
    launcher.add_server(
        name="Math-Expert",
        model_path=math_model_path,
        # model_path="./models/math_model_q4_k_m.gguf",
        port=math_port,
        system_prompt="You are a mathematics expert. Provide clear, step-by-step solutions to mathematical problems. Include explanations for each step.",
        gpu_id=resolve_gpu("Math-Expert"),
        n_ctx=math_n_ctx,
        n_batch=math_n_batch
    )
    
    # Add Physics Expert (8B model)
    launcher.add_server(
        name="Physics-Expert",
        model_path=physics_model_path,
        # model_path="./models/physics_model_q4_k_m.gguf",
        port=physics_port,
        system_prompt="You are a physics expert. Explain physics concepts clearly with equations and real-world examples.",
        gpu_id=resolve_gpu("Physics-Expert"),
        n_ctx=physics_n_ctx,
        n_batch=physics_n_batch
    )

    # Add Teacher fallback role (local stand-in for external Gemini)
    launcher.add_server(
        name="Teacher",
        model_path=teacher_model_path,
        port=teacher_port,
        system_prompt="You are a senior teacher model used as fallback when specialist agents cannot answer. Provide accurate, well-structured answers with concise reasoning.",
        gpu_id=resolve_gpu("Teacher"),
        n_ctx=teacher_n_ctx,
        n_batch=teacher_n_batch
    )

    # Start all servers
    launcher.start_all()

if __name__ == "__main__":
    print("""
    ╔══════════════════════════════════════════════════════════╗
    ║         Multi-Agent LLM System Launcher                 ║
    ║                                                          ║
    ║  Each agent runs independently on a separate port       ║
    ║  with its own model and configuration.                  ║
    ╚══════════════════════════════════════════════════════════╝
    """)
    
    main()
