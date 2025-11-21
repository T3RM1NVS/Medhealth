import subprocess
import re
from fastapi import FastAPI
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware

# Paths
LLAMA_CLI_PATH = "./llama-cli"        # your llama.cpp binary
MODEL_PATH = "medllama2_7b.Q5_K_M.gguf"

app = FastAPI()

# Allow all CORS requests (for frontend)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Request model
class Query(BaseModel):
    prompt: str

@app.post("/ask")
async def ask_ai(query: Query):
    try:
        # Run the llama.cpp CLI with your GGUF model
        result = subprocess.run(
            [
                LLAMA_CLI_PATH,
                "-m", MODEL_PATH,
                "-p", query.prompt,
                "-t", "8",
                "--color"  # optional for readable text
            ],
            capture_output=True,
            text=True,
            timeout=90  # max 2 minutes
        )

        output = result.stdout.strip()

        # 1️⃣ Remove the prompt echo if present
        if output.startswith(query.prompt):
            output = output[len(query.prompt):].strip()

        # 2️⃣ Remove [end of text] or token IDs like [10]
        output = output.replace("[end of text]", "")
        output = re.sub(r"\[\d+\]", "", output)

        # 3️⃣ Clean up whitespace
        output = output.strip()

        if not output:
            output = "⚠️ No response from model."

        return {"response": output}

    except subprocess.TimeoutExpired:
        return {"response": "⚠️ The model took too long to respond."}
    except Exception as e:
        return {"response": f"⚠️ Error running model: {e}"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("server:app", host="0.0.0.0", port=8000, reload=True)
