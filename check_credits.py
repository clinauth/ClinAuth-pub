import os
import requests

# Use the OPENROUTER_API_KEY environment variable to authenticate with OpenRouter,
# and check the remaining credits for the account.

api_key = os.environ.get("OPENROUTER_API_KEY")

if not api_key:
    print("Error: OPENROUTER_API_KEY environment variable not found.")
    exit(1)

try:
    response = requests.get(
        "https://openrouter.ai/api/v1/credits",
        headers={"Authorization": f"Bearer {api_key}"}
    )

    if response.status_code == 200:
        data = response.json().get("data", {})

        # Uncomment the line below if you ever need to see the raw API output
        # print(f"Raw data from OpenRouter: {data}")

        # The exact keys OpenRouter uses
        total_purchased = data.get("total_credits", 0.0)
        total_used = data.get("total_usage", 0.0)

        remaining_balance = total_purchased - total_used

        print("=== OpenRouter API Balance ===")
        print(f"Total Purchased: ${total_purchased:.4f}")
        print(f"Total Used:      ${total_used:.4f}")
        print(f"Remaining:       ${remaining_balance:.4f}")
        print("==============================")

    else:
        print(f"Failed to fetch credits. Status Code: {response.status_code}")
        print(f"Response: {response.text}")

except Exception as e:
    print(f"An error occurred: {e}")
