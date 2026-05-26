import os
from dotenv import load_dotenv

load_dotenv()

# Replace with your actual API endpoint and parameters
API_ENDPOINT = "http://api.openweathermap.org/data/2.5/weather"
CITY_NAME = "London"

OPENWEATHER_API_KEY=your_test_api_key_here

def fetch_weather(city_name):
    api_key = os.getenv("OPENWEATHER_API_KEY")

    params = {
        'q': city_name,
        'appid': api_key,
        'units': 'metric',  # Use metric units (celsius)
        'lang': 'en'       # Language
    }

    response = requests.get(API_ENDPOINT, params=params)

    if response.status_code == 200:
        data = response.json()
        return data
    else:
        print("Failed to fetch data")
        return None


if __name__ == "__main__":
    city_name = input('Enter the name of a city: ')
    weather_data = fetch_weather(city_name)
    if weather_data is not None:
        print(f"Weather in {city_name}:")
        print(f"Temperature: {weather_data['main']['temp']}°C")
        print(f"Humidity: {weather_data['main']['humidity']}%")
        # You can add more details as required
