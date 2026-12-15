import webview
from predict import predict
import base64
from io import BytesIO


class Api:
    """Backend of the webview API."""
    def process_img_path(self, img_path: str) -> dict:
        """
        Calls the prediction of the given image and returns the prediction of the model.

        Args:
            img_path: absolute path to the image on the device

        Returns:
            Dictionary containing the predicted class, the predicted probability and the given image as a base64 encoded string.
        """
        print(img_path)
        pred, cert, img_pil = predict(img_path=img_path)
        buffer = BytesIO()
        img_pil.save(buffer, "JPEG")
        img_string = base64.b64encode(buffer.getvalue()).decode("utf-8")
        return {"pred": pred,
                "cert": f"{(cert * 100)} %",
                "img_b64": f"data:image/jpeg;base64,{img_string}"}


if __name__ == "__main__":
    api = Api()
    webview.create_window("Api", "index.html", js_api=api)
    webview.start() # Start UI
