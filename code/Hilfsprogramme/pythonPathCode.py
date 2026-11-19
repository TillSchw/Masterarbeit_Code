
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
data_path = PROJECT_ROOT /"data"/"NewJSONFormatData"/"kisti_paper_SMALL.json"




import sys
config_file = "config2.json" # standard config_file wenn keine über die Console spezifiziert wurde
if len(sys.argv) > 1:
    config_file = sys.argv[1]







if __name__ == "__main__":
    pass





from datetime import datetime
now = datetime.now()
timestamp = now.strftime("%d_%m_%y-%H_%M")