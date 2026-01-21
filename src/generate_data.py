import random
import csv

# File path
file_path = "data/ride_requests.csv"

# Cities
cities = ["Dubai", "Riyadh", "Karachi"]

# Create data
rows = []
for i in range(1, 101):
    ride_id = i
    city = random.choice(cities)
    distance_km = round(random.uniform(1, 30), 2)
    price = round(distance_km * random.uniform(1.5, 3.0), 2)
    cancelled = random.choice([0, 0, 0, 1])  # mostly not cancelled

    rows.append([ride_id, city, distance_km, price, cancelled])

# Write CSV
with open(file_path, "w", newline="") as file:
    writer = csv.writer(file)
    writer.writerow(
        ["ride_id", "city", "distance_km", "price", "cancelled"]
    )
    writer.writerows(rows)

print("ride_requests.csv created successfully 🚕")
