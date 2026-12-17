# csci116-final-project
This repository contains all of the code I have written to complete my final project for the Harvard Extension School course CSCI 116: Dynamic Modeling and Forecasting in Big Data. Visit my website at https://housing.evan-smith.com to interact with this dashboard through your web browser if interested.

## AI Usage
Gemini Hydrogen 4.0 was used for the purpose of debugging and writing scripts. Each code file contains comments noting where Gemini Hydrogen 4.0 was used and if it was used to generate the script in it's entirety. I utilized a significant amount of iteration with Gemini Hydrogen 4.0 to create the db.py and app.py files, where I did very little coding by hand (primarily for time reasons and because I haven't used NiceGUI before). Looking back, I'm really surprised that prompt engineering in general has become so effective that I can use a widely available AI/LLM Model to develop a very usable dashboard in a matter of days. All of the inputs and outputs have been tested and reviewed by hand, especially the income estimate calculations and metric derivations, as I will never trust the output of AI at face value. Gemini Hydrogen 4.0 was also used to review my writing and provide some wording changes to improve the clarity and conciseness of what I was attempting to convey. I also found out about the Neural 
Network Autoregressive model by using Gemini Hydrogen 4.0 to search for suitable neural network models for 
forecasting purposes. I'm very happy with that particular model as it was already included in the forecast R library which I was 
already using and familiar with.

## Reproducing Results
I am unable to directly provide the source data files as they exceed 100 GB in file size (and I don't have sufficient cloud storage capabilities to support this), but all of the consolidated data actually used for forecasting and within the application are in city_data.db, housing_data.db, and housing_predictions.db.

The code used in the data_preparation folder was used to obtain 2025 and 2026 Known offenses data as well as the Electricity and Natural Gas data from the Energy Information Administration.

The populate_database.py function from the database folder was used to consolidate all of the downloaded data files into housing_data.db, whereas the prepare_city_tables.R function from the modeling folder was used to populate city_data.db based on the data from housing_data.db. From there, all of the model training, testing, and forecasting was performed in forecast_housing_prices.R with the results saved to housing_predictions.db.

The db.py file then reads in all of the relevant information from the three databases and performs any additional calculations/estimations needed for use in the app.py file, which houses the actual interactive dashboard.