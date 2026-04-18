import requests
import json

def test_surveillance_run(device_id="MD-1000", days_back=30):
    url = "http://localhost:8000/api/surveillance/run"
    payload = {
        "device_id": device_id,
        "days_back": days_back
    }
    
    print(f"🚀 Triggering Multi-Agent Surveillance for {device_id}...")
    
    try:
        response = requests.post(url, json=payload)
        response.raise_for_status()
        
        data = response.json()
        print("\n✅ Surveillance Run Completed Successfully!")
        print("-" * 50)
        
        # Pretty print the final JSON output
        print(json.dumps(data, indent=2))
        
    except requests.exceptions.ConnectionError:
        print("❌ Error: Could not connect to the API. Ensure Docker containers are fully running.")
    except Exception as e:
        print(f"❌ An error occurred: {str(e)}")

if __name__ == "__main__":
    test_surveillance_run()
