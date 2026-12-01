from .preprocessing import MakeClassificationCSV


def main():
    print("=" * 50)
    print("HOTEL CANCELLATION CLASSIFICATION")
    print("=" * 50)

    df = MakeClassificationCSV()


if __name__ == "__main__":
    main()