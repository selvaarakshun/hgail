import carla

client = carla.Client("127.0.0.1", 2000)
client.set_timeout(15.0)

world = client.get_world()
weather = world.get_weather()
settings = world.get_settings()

print("========== CARLA WORLD ==========")
print("Map:", world.get_map().name)

print("\n========== ACTUAL WEATHER ==========")

fields = [
    "cloudiness",
    "precipitation",
    "precipitation_deposits",
    "wind_intensity",
    "fog_density",
    "wetness",
    "sun_azimuth_angle",
    "sun_altitude_angle",
]

for field in fields:
    print(f"{field}: {getattr(weather, field)}")

print("\n========== WORLD SETTINGS ==========")
print("Synchronous mode:", settings.synchronous_mode)
print("Fixed delta:", settings.fixed_delta_seconds)
print("No rendering:", settings.no_rendering_mode)

print("\n========== TRAFFIC ==========")
vehicles = world.get_actors().filter("vehicle.*")
walkers = world.get_actors().filter("walker.pedestrian.*")

print("Vehicles:", len(vehicles))
print("Walkers:", len(walkers))
