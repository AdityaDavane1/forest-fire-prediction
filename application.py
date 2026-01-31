import pickle
import pandas as pd
from flask import Flask, request, render_template

application = Flask(__name__)
app = application

# Load model and scaler
ridge_model = pickle.load(open('models/ridge.pkl', 'rb'))
standard_scaler = pickle.load(open('models/scaler.pkl', 'rb'))

@app.route('/', methods=['GET'])
def index():
    return render_template('index.html', result=None)

@app.route('/predictdata', methods=['POST'])
def predict_datapoint():

    Temperature = float(request.form['Temperature'])
    RH = float(request.form['RH'])
    Ws = float(request.form['Ws'])
    Rain = float(request.form['Rain'])
    FFMC = float(request.form['FFMC'])
    DMC = float(request.form['DMC'])
    ISI = float(request.form['ISI'])
    Classes = float(request.form['Classes'])
    Region = float(request.form['Region'])

    # IMPORTANT: order must be SAME as training
    input_df = pd.DataFrame(
        [[Temperature, RH, Ws, Rain, FFMC, DMC, ISI, Classes, Region]],
        columns=[
            'Temperature',
            'RH',
            'Ws',
            'Rain',
            'FFMC',
            'DMC',
            'ISI',
            'Classes',
            'Region'
        ]
    )

    scaled_data = standard_scaler.transform(input_df)
    result = round(ridge_model.predict(scaled_data)[0], 2)

    return render_template('index.html', result=result)

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5001, debug=True)
