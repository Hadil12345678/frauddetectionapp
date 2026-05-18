import uvicorn
import os

def main():
    port = int(os.getenv("PORT", "8000"))
    uvicorn.run(
        "backend.main:app",
        host="127.0.0.1",   # local فقط
        port=port,
        reload=False,       # مهم باش ما يعملش crash مع TensorFlow
        workers=1,          # مهم في Windows
        log_level="info",
    )

if __name__ == "__main__":
    main()