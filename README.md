Plant Disease Detection



A deep learning-based web application that detects plant diseases from leaf images using Convolutional Neural Networks (CNN).



About the Project



Plant Disease Detection is a web application designed to identify plant diseases through image classification. Users can upload an image of a plant leaf and receive a predicted disease category.



The application uses a trained CNN model developed with TensorFlow and provides predictions through a FastAPI backend.



Features



\- Upload plant leaf images.

\- AI-based disease classification.

\- Predicts multiple plant disease categories.

\- Web-based interface for displaying prediction results.



Technologies Used



\- Python

\- TensorFlow

\- Convolutional Neural Network (CNN)

\- FastAPI

\- HTML

\- CSS

\- JavaScript



Supported Disease Categories



\- Pepper Bacterial Spot

\- Pepper Healthy

\- Potato Early Blight

\- Potato Late Blight

\- Tomato Early Blight

\- Tomato Healthy



Project Structure



text

plant-disease-detection/

├── app/

│   └── main.py

├── model/

│   └── plant\_disease\_model.keras

├── templates/

│   └── index.html

├── static/

├── train\_model.py

├── download\_dataset.py

├── download\_images.py

├── .gitignore

└── README.md





Installation and Setup



1\. Clone the repository:



&#x20;  git clone https://github.com/tanishka-sh19/plant-disease-detection.git`



2\. Navigate to the project folder:



&#x20;  cd plant-disease-detection`



3\. Create a virtual environment:



&#x20;  python -m venv venv`



4\. Activate the virtual environment (Windows):



&#x20;  venv\\Scripts\\activate`



5\. Install the required dependencies:



&#x20;  pip install tensorflow fastapi uvicorn python-multipart pillow numpy`



6\. Run the application:



&#x20;  python -m uvicorn app.main:app --reload`



7\. Open your browser and visit:



&#x20;  http://127.0.0.1:8000`



Project Type



Academic / Personal Project

