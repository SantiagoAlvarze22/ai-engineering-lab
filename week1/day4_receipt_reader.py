import os
from datetime import date
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

load_dotenv(override=True)
client = genai.Client()
model = os.environ["GEMINI_MODEL"]

MIME_TYPE = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png"}


class Article(BaseModel):
    article: str | None = Field(
        default=None,
        description="Name of the articles purchased in the store",
    )
    amount: int | None
    price: float | None


class Receipts(BaseModel):
    name: str | None = Field(
        default=None, description="Name of the store where the purchase was made"
    )
    purchase_date: date | None = Field(default=None, description="Date where the purchase was done")
    address: str | None = Field(
        default=None, description="null if not mentioned the address of the store"
    )
    payment_method: str | None = Field(
        default=None, description="null if not mentioned the payment method"
    )
    subtotal: float | None = Field(
        default=None, description="The price of the products with no tax included"
    )
    tax: float | None = Field(
        default=None,
        description="amount in money, not the percentage",
    )
    total: float | None = Field(default=None, description='The grand total of the purchase')
    receipt: bool | None = Field(
        default=None,
        description="The receipt shows that the purchase is already paid. True only if appears any of these, the payment method, card number, amount charged, and False if the date of payment is in the future according to the date the image has",
    )
    articles: list[Article]


def describe_receipt(path: str) -> Receipts | None:
    image_bytes = Path(path).read_bytes()
    image_part = types.Part.from_bytes(
        data=image_bytes,
        mime_type=MIME_TYPE[Path(path).suffix.lower()],
    )

    response = client.models.generate_content(
        model=model,
        contents=image_part,
        config=types.GenerateContentConfig(
            system_instruction="""Extract the products orders. Use only information present in the image""",
            temperature=0,
            response_mime_type="application/json",
            response_schema=Receipts,
        ),
    )

    # in case the receipt property is False
    parsed = response.parsed
    if parsed is None or not parsed.receipt:
        return None
    return parsed


def check_totals(receipt: Receipts) -> None:
    """Verify the model's numbers instead of trusting them blindly."""
    if None in (receipt.subtotal, receipt.tax, receipt.total):
        print("Skipping checks: subtotal, tax or total is missing")
        return

    items_sum = 0
    for article in receipt.articles:
        items_sum += article.price * article.amount

    # Check 1: items vs subtotal (round to cents to avoid float errors)
    if round(items_sum, 2) == round(receipt.subtotal, 2):
        print(f"Check 1 OK: items sum {items_sum:.2f} = subtotal {receipt.subtotal:.2f}")
    else:
        print(f"Check 1 FAILED: items sum {items_sum:.2f} != subtotal {receipt.subtotal:.2f}")

    # Check 2: subtotal + tax vs total
    expected_total = receipt.subtotal + receipt.tax
    if round(expected_total, 2) == round(receipt.total, 2):
        print(f"Check 2 OK: subtotal + tax {expected_total:.2f} = total {receipt.total:.2f}")
    else:
        print(f"Check 2 FAILED: subtotal + tax {expected_total:.2f} != total {receipt.total:.2f}")


if __name__ == "__main__":
    receipt = describe_receipt("week1/images/receipt1.png")
    if receipt is None:
        print("It is not a receipt")
    else:
        print(receipt.model_dump_json(indent=2))
        check_totals(receipt)
