class DetectionAgent:

    def __init__(self, dataframe):
        self.df = dataframe

    def detect_missing(self):
        missing_report = {}

        for column in self.df.columns:
            missing_count = self.df[column].isnull().sum()

            if missing_count > 0:
                missing_percentage = (missing_count / len(self.df)) * 100

                missing_report[column] = {
                    "count": int(missing_count),
                    "percentage": round(missing_percentage, 2)
                }

        return missing_report
