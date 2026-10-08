from pathlib import Path

PROJECT_DIR = Path(r"C:\Users\HP\Downloads\glaucoma_project")

TRAIN_DIR = PROJECT_DIR / "processed_data" / "classification" / "train"

glaucoma_count = len(list((TRAIN_DIR / "glaucoma").glob("*.jpg")))
normal_count = len(list((TRAIN_DIR / "normal").glob("*.jpg")))

print("=" * 50)
print("TRAINING CLASS BALANCE")
print("=" * 50)

print("Glaucoma images:", glaucoma_count)
print("Normal images:", normal_count)
print("Total images:", glaucoma_count + normal_count)

difference = abs(glaucoma_count - normal_count)

print("Difference:", difference)

if glaucoma_count == normal_count:
    print("\nTraining dataset is perfectly balanced.")
else:
    print("\nTraining dataset is imbalanced.")