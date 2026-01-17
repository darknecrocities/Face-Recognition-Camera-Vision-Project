print("MLA1 Face Recognition")
print("1. Capture Images")
print("2. Train")
print("3. Live Detection")

choice = input("Choose: ")

if choice == "1":
    import capture_images
elif choice == "2":
    import train_model
elif choice == "3":
    import live_recognition
