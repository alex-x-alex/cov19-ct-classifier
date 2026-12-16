from ui import Api
import webview

if __name__ == "__main__":
    webview.create_window("UI", "ui/index.html", js_api=Api())
    webview.start()