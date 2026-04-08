import numpy as np
from flask import Flask,render_template,request
import math
import pickle
app=Flask(__name__)
model2=pickle.load(open('model.pkl','rb'))

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict',methods=['POST'])
def predict():
    int_features=[int(i) for i  in request.form.values()] #1,3,4
    final_features=np.array(int_features).reshape(1,-1)#to convert to 2 dimension [[1,2,3,4]]
    prediction=model2.predict(final_features)
    output=round(prediction[0],2)#round it to 2 decimal places
    return render_template('index.html',predict_text="Number of weekly rides {}".format(math.floor(output)))#show full value not decimal value

if __name__=="__main__":
    app.run(debug=True)
   