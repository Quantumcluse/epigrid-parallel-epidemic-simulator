"""Start EpiGrid:  python run_server.py   then open http://127.0.0.1:8000"""
import argparse
import multiprocessing as mp

if __name__ == "__main__":
    mp.freeze_support()
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args()

    import uvicorn
    from server.app import app

    print(f"\n  EpiGrid running at  http://{args.host}:{args.port}\n")
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")
