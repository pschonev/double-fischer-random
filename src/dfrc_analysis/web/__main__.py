import uvicorn

from dfrc_analysis.web.app import create_app

HOST = "127.0.0.1"
PORT = 47322


def main() -> None:
    uvicorn.run(create_app, factory=True, host=HOST, port=PORT)


if __name__ == "__main__":
    main()
