import streamlit as st
from streamlit_option_menu import option_menu
import os

# Set XLA flags for GPU libdevice path
os.environ['XLA_FLAGS'] = '--xla_gpu_cuda_data_dir=/usr/lib/nvidia-cuda-toolkit'

import tensorflow as tf
# Enable GPU memory growth to avoid pre-allocating all VRAM
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    for gpu in gpus:
        tf.config.experimental.set_memory_growth(gpu, True)

import numpy as np
from PIL import Image
import requests
from streamlit_elements import elements, mui

# Import video detection utility
from pages.utils.video_detection import predict_video, save_uploaded_video, cleanup_temp_file

# Get the base directory - go up two levels from this file to reach Deepcatcher_Detection
base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Fine-tuned Xception model (Keras 3 .keras format)
# Binary classification: sigmoid output, 299x299 input, rescale 1/255
MODEL_PATH = os.path.join(base_dir, 'models', 'xception_finetuned.keras')

# Model configuration - Xception expects 299x299
MODEL_INPUT_SIZE = (299, 299)

# Initialize model as None - will be loaded when needed
model = None

def load_model_safe(model_path):
    '''
    Safely load the fine-tuned Xception model (Keras 3 .keras format)
    '''
    try:
        st.info("Loading model...")
        loaded_model = tf.keras.models.load_model(model_path, compile=False)
        st.success("Model loaded successfully!")
        return loaded_model
    except Exception as e:
        st.error(f"Failed to load model: {str(e)}")
        return None

# Set the page configuration
st.set_page_config(page_title="Deepcatcher Demo - Prediction", page_icon=":computer:")

# Set the sidebar title
st.sidebar.title("Deepcatcher Demo")

# Set the options in the sidebar
options = st.sidebar.radio("Select an option: ", ["Predict Menu"])

# Function to preprocess the uploaded image
def preprocess_image(image, target_size):
    '''
    Function to preprocess the uploaded image for prediction.
    Handles images of ANY size — automatically resizes to the model's
    expected input dimensions (299×299 for Xception).
    params:
        image: Uploaded image (file-like object or path)
        target_size: Target size for the image (width, height)
    returns:
        Preprocessed numpy array ready for model prediction, or None on error
    '''
    try:
        # Open the image
        img = Image.open(image)

        # Convert to RGB (in case of alpha channel or grayscale)
        img = img.convert("RGB")

        original_size = img.size  # (width, height)

        # Resize if the image doesn't match the target size
        if original_size != target_size:
            st.info(
                f"📐 Image resized from {original_size[0]}×{original_size[1]} "
                f"to {target_size[0]}×{target_size[1]} for model input."
            )
            img = img.resize(target_size, Image.LANCZOS)
        
        # Convert to numpy array and normalize to [0, 1]
        img = np.array(img, dtype=np.float32) / 255.0

        # Expand the dimensions for the batch
        img = np.expand_dims(img, axis=0)

        return img
    except Exception as e:
        st.error(f"Error preprocessing image: {str(e)}")
        return None

# Function to perform prediction
def predict(image_data, model):
    '''
    Function to perform prediction on the image data using the model
    params:
        image_data: Preprocessed image data
        model: Trained model
    '''
    try:
        # Perform prediction on the image data
        prediction = model.predict(image_data, verbose=0)

        # Handle binary classification (sigmoid output - single value)
        # Model outputs: > 0.5 = Real, <= 0.5 = Fake
        pred_value = float(prediction[0][0])
        
        if pred_value > 0.5:
            predicted_class = 'Real'
            confidence = pred_value * 100
        else:
            predicted_class = 'Fake'
            confidence = (1 - pred_value) * 100

        return predicted_class, confidence
    except Exception as e:
        st.error(f"Prediction Error: {str(e)}")
        return None, None

def get_user_id(token):
    '''
    Function to get the user ID from the API using the token
    params:
        token: Token of the authenticated user
    '''
    # Set the URL of the API
    url_api = "http://127.0.0.1:8000/user-service/user/id/"

    # Set the headers with the token
    headers = {'Authorization': f'Token {token}'}
    try:
        # Make the GET request to the API
        response = requests.get(url_api, headers=headers)

        # Check the status code of the response
        if response.status_code == 200:
            # If the response is successful, return the user ID
            return response.json().get('user_id')
        else:
            # If there is an error, display the error message
            st.error(f"Error at getting the User ID. Status Code: {response.status_code}")
            return None
    except Exception as e:
        st.error(f"Error at making the request: {str(e)}")
        return None

def save_prediction(user_id, predicted_class, confidence, image_file, token):
    '''
    Function to save the prediction result in the API
    params:
        user_id: User ID
        predicted_class: Predicted class of the image (Real/Fake)
        confidence: Confidence of the prediction
        image_file: Uploaded image file to save
        token: Token of the authenticated user
    '''
    # Set the URL of the API
    url_api = "http://127.0.0.1:8000/user-service/predictions/"

    # Set the headers with the token
    headers = {'Authorization': f'Token {token}'}

    # Set the data and files to send in the POST request
    files = {'image': image_file}
    data = {
        'predicted_class': predicted_class,
        'confidence': confidence,
        'user': user_id,
    }

    # Make the POST request to the API
    response = requests.post(url_api, headers=headers, data=data, files=files)

    # Check the status code of the response
    if response.status_code == 201:
        # If the response is successful, display the success message
        success_message = "Prediction successfully saved in the application."
        st.success(success_message)
    else:
        # If there is an error, display the error message
        error_message = f"Error at saving the prediction result: {response.status_code} - {response.json()}"
        st.error(error_message)

# ----------------------------------------------------------------------------------------------------------------
# Delete Functionality
# ----------------------------------------------------------------------------------------------------------------

def delete_prediction(prediction_id, token):
    ''' 
    Function to delete request to the API to delete a prediction
    params:
        prediction_id: Prediction ID to delete
        token: Token of the authenticated user
    '''
    # Set the URL of the API
    url_api = f"http://127.0.0.1:8000/user-service/predictions/{prediction_id}/"

    # Set the headers with the token
    headers = {'Authorization': f'Token {token}'}

    # Make the DELETE request to the API
    response = requests.delete(url_api, headers=headers)

    # Check the status code of the response
    if response.status_code == 204:
        return True, None  # Success, no error message
    else:
        return False, f"Error deleting the prediction: {response.status_code} - {response.json()}"

# Function to create a delete callback
def create_delete_callback(prediction_id, token, success_callback, error_callback):
    ''' 
    Define the callback function to set the prediction ID and 
    token and calls the delete_prediction function
    params:
        prediction_id: Prediction ID to delete
        token: Token of the authenticated user
        success_callback: Callback function to handle success message
        error_callback: Callback function to handle error message
    '''
    # Define the callback function
    def callback():
        # Call the delete prediction function
        success, error_message = delete_prediction(prediction_id, token)

        # Check if the deletion was successful
        if success:
            success_callback() # Call the success callback
        else:
            error_callback(error_message) # Call the error callback
    return callback

# ----------------------------------------------------------------------------------------------------------------
# Prediction History View
# ----------------------------------------------------------------------------------------------------------------

def get_prediction_history(user_id, token):
    '''
    Function to get request to the API to get the prediction history for a user
    params:
        user_id: User ID
        token: Token of the authenticated user
    '''
    # Set the URL of the API
    url_api = f"http://127.0.0.1:8000/user-service/predictions/?user={user_id}"

    # Set the headers with the token
    headers = {'Authorization': f'Token {token}'}

    # Make the GET request to the API
    response = requests.get(url_api, headers=headers)

    # Check the status code of the response
    if response.status_code == 200:
        # If the response is successful, return the predictions
        return response.json()
    else:
        # If there is an error, display the error message
        st.error(f"Error at getting predictions history for this user.")
        st.error(f"The Error was: {response.status_code} - {response.json()}")
        return []

def display_prediction_history(predictions, token):
    '''
    Display the prediction history in a card format 
    using Mui components of Streamlit-Elements
    params:
        predictions: List of prediction history
        token: Token of the authenticated user
    '''
    if predictions:
        st.subheader('Predictions History')

        # Set the elements container to display the history
        with elements("history"):

            # Sort by timestamp descending
            predictions = sorted(predictions, key=lambda x: x['timestamp'], reverse=True)  

            # Iterate over the predictions
            for prediction in predictions:

                # Ensure the ID is captured correctly
                prediction_id = prediction['id']  

                # Determine the color of the typography based on the predicted class
                color = "green" if prediction['predicted_class'] == 'Real' else "red"

                # Placeholder to display the prediction
                placeholder = st.empty()

                # Display the prediction in a card format
                with mui.Card(sx={"maxWidth": 700, "margin": "20px auto", "border-radius": 10, 
                                  "border": f"2px solid {color}", 
                                  "boxShadow": "0 0 10px rgba(0, 0, 0, 0.1)"}, 
                                  variant="outlined"):
                    # Card content
                    with mui.Grid(container=True, spacing=2):
                        # Display the image of the prediction
                        with mui.Grid(item=True, xs=12, sm=3):
                            mui.CardMedia(
                                component="img",
                                height="auto",
                                width="100%",
                                image=prediction['image'],  
                                alt="Image Prediction"
                            )
                        # Display the prediction details
                        with mui.Grid(item=True, xs=12, sm=8):
                            mui.CardContent(sx={"height": "100%"})(
                                # Showing Predicted Class
                                mui.Typography(
                                    f"{prediction['predicted_class']}",
                                    style={"fontSize": "1.5rem", "fontWeight": "bold", "color": color},
                                    variant="h5"
                                ),
                                mui.Divider(),
                                # Spacer
                                mui.Box(sx={"height": 10}),
                                mui.Typography(
                                    f"Confidence of {prediction['confidence']:.2f}%",
                                    style={"fontSize": "1rem", "fontWeight": "bold"}
                                ),
                                mui.Typography(
                                    # Separate the date and time
                                    f"Saved the date {prediction['timestamp'].split('T')[0]} at {prediction['timestamp'].split('T')[1].split('.')[0]}",
                                    style={"fontSize": "0.9rem"}
                                )
                            )
                    # Card actions
                    with mui.CardActions(sx={"display": "flex", "justifyContent": "space-between"}):
                        # Delete button for the prediction
                        mui.Button(
                            "Delete", 
                            size="small",
                            sx={"backgroundColor": "red", "color": "white", "marginLeft": "auto"},
                            onClick=create_delete_callback(prediction_id, token, 
                                               lambda: show_delete_success(placeholder), 
                                               lambda error_message: show_delete_error(placeholder, error_message))  # Use the callback function
                        )
    else:
        st.info('No hay predicciones disponibles.')

def show_delete_success(placeholder):
    '''
    Show success message after deleting a prediction
    '''
    # Display the success message after deleting the prediction
    with placeholder:
        with st.expander("Delete Status", expanded=True):
            st.success(f"Prediction successfully deleted.")

def show_delete_error(placeholder, error_message):
    '''
    Show error message after failed to delete a prediction
    '''
    # Display the error message after failing to delete the prediction
    with placeholder:
        with st.expander("Delete Status", expanded=True):
            st.error(f"Error deleting prediction: {error_message}")

def history_view():
    ''' 
    Prediction history view to display the prediction history 
    '''
    if 'authenticated' in st.session_state and st.session_state.authenticated:
        # Get the user ID
        user_id = get_user_id(st.session_state.token)

        # If the user ID is available
        if user_id:
            # Get the predictions of the user
            predictions = get_prediction_history(user_id, st.session_state.token)

            # Call the function to display the prediction history
            display_prediction_history(predictions, st.session_state.token)
        else:
            st.error('Unable to get the user ID.')
    else:
        st.warning('History is empty.')
        st.warning('Please login to view prediction history.')

# ----------------------------------------------------------------------------------------------------------------
# Prediction View
# ----------------------------------------------------------------------------------------------------------------

def predict_view():
    '''
    Prediction view to upload images and display the prediction result
    '''
    global model
    
    # Load the model if not already loaded
    if model is None:
        with st.spinner('Loading model...'):
            model = load_model_safe(MODEL_PATH)
            if model is None:
                st.error("Failed to load the prediction model. Please check the model files.")
                return
    
    # Header title for the predict view
    st.header("Image Classification: Real vs. Fake")

    st.info("📷 Upload one or more images to detect if they are Real or AI-generated Fake.")
    
    # Set the File Uploader
    uploaded_files = st.file_uploader("Choose images...", type=["jpg", "jpeg", "png"], accept_multiple_files=True, key="image_uploader")

    if uploaded_files:
        # Set the number of columns per row
        cols_per_row = 3

        if len(uploaded_files) <= 2:
            cols = st.columns(len(uploaded_files))
            for i, uploaded_file in enumerate(uploaded_files):

                # Set the index
                index = i

                # Preprocess the uploaded image
                image = preprocess_image(uploaded_file, target_size=MODEL_INPUT_SIZE)

                if image is not None:
                    # Perform prediction
                    predicted_class, confidence = predict(image, model)

                    if predicted_class is not None:
                        # Display prediction result
                        cols[i].image(uploaded_file, caption=f'Uploaded Image ({predicted_class}, {confidence:.2f}%)', use_column_width=True)

                        # Place the save button in the correct column
                        with cols[i]:
                            # Color indicator
                            color = "🟢" if predicted_class == "Real" else "🔴"
                            st.markdown(f"**{color} {predicted_class}** — Confidence: **{confidence:.1f}%**")

                            # Save prediction button with index image
                            if st.button(f"Save Prediction {index+1}", key=f"save_img_{index}"):
                                # Check if the user is authenticated
                                if 'authenticated' in st.session_state and st.session_state.authenticated:
                                    # Get the user ID
                                    user_id = get_user_id(st.session_state.token)

                                    # Get the current predictions saved of the user
                                    predictions = get_prediction_history(user_id, st.session_state.token)

                                    # Check if the user has already exceeded the limit of 10 saved predictions
                                    if len(predictions) >= 10:
                                        st.warning('You have reached the limit of 10 saved predictions.')
                                    else:
                                        # Save the prediction
                                        with st.expander("Prediction Status", expanded=True):
                                            save_prediction(user_id, predicted_class, confidence, uploaded_file, st.session_state.token)
                                else:
                                    st.warning('Please login to save the prediction.')
        else:
            # Calculate the number of rows based on the number of uploaded files
            rows = (len(uploaded_files) + cols_per_row - 1) // cols_per_row

            # Iterate over the rows and columns to display the uploaded images
            for row in range(rows):
                # Create columns for each row
                cols = st.columns(cols_per_row)

                # Iterate over the columns in each row
                for col_index in range(cols_per_row):

                    # Calculate the index of the uploaded file
                    index = row * cols_per_row + col_index

                    # Check if the index is less than the number of uploaded files
                    if index < len(uploaded_files):

                        # Set the current uploaded file based on the index
                        uploaded_file = uploaded_files[index]

                        # Set the column to display the uploaded image using the current column index
                        with cols[col_index]:
                            # Preprocess the uploaded image
                            image = preprocess_image(uploaded_file, target_size=MODEL_INPUT_SIZE)

                            if image is not None:
                                # Perform prediction
                                predicted_class, confidence = predict(image, model)

                                if predicted_class is not None:
                                    # Display prediction result
                                    st.image(uploaded_file, caption=f'Uploaded Image ({predicted_class}, {confidence:.2f}%)', use_column_width=True)

                                    # Color indicator
                                    color = "🟢" if predicted_class == "Real" else "🔴"
                                    st.markdown(f"**{color} {predicted_class}** — Confidence: **{confidence:.1f}%**")

                                    # Save prediction button with index image            
                                    if st.button(f"Save Prediction {index+1}", key=f"save_img_grid_{index}"):
                                        # Check if the user is authenticated
                                        if 'authenticated' in st.session_state and st.session_state.authenticated:
                                            # Get the user ID
                                            user_id = get_user_id(st.session_state.token)

                                            # Get the current predictions saved of the user
                                            predictions = get_prediction_history(user_id, st.session_state.token)
                                            
                                            # Check if the user has already exceeded the limit of 10 saved predictions
                                            if len(predictions) >= 10:
                                                st.warning('You have reached the limit of 10 saved predictions.')
                                            else:
                                                # Save the prediction
                                                with st.expander("Prediction Status", expanded=True):
                                                    save_prediction(user_id, predicted_class, confidence, uploaded_file, st.session_state.token)
                                        else:
                                            st.warning('Please login to save the prediction.')


# ----------------------------------------------------------------------------------------------------------------
# Video Prediction View
# ----------------------------------------------------------------------------------------------------------------

def video_predict_view():
    '''
    Video prediction view — upload a video and detect deepfake using CNN + LSTM
    '''
    st.header("🎥 Video Deepfake Detection")
    st.info("Upload a video to analyze it for deepfake manipulation using **Xception CNN** (frame analysis) + **LSTM** (temporal analysis).")

    # How it works expander
    with st.expander("ℹ️ How does video detection work?", expanded=False):
        st.markdown("""
        **Step-by-step process:**
        1. **Frame Extraction** — Evenly-spaced frames are sampled from the video
        2. **Face Detection** — MTCNN detects and crops faces from each frame
        3. **CNN Analysis** — Fine-tuned Xception analyzes each face individually for deepfake artifacts
        4. **Temporal Analysis** — LSTM analyzes the sequence of frames to detect temporal inconsistencies (flickering, unnatural motion)
        5. **Combined Score** — CNN (40%) + LSTM (60%) scores are combined for the final verdict
        
        **Why two models?**
        - **CNN (Xception)** catches per-frame artifacts: blurring, skin texture, lighting
        - **LSTM** catches temporal artifacts: unnatural blinking, flickering, motion inconsistencies
        - Together they are more accurate than either alone
        """)

    # File uploader for video
    uploaded_video = st.file_uploader(
        "Choose a video...",
        type=["mp4", "avi", "mov", "mkv", "webm"],
        accept_multiple_files=False,
        key="video_uploader"
    )

    if uploaded_video is not None:
        # Display the uploaded video
        st.video(uploaded_video)

        st.markdown(f"**Uploaded:** {uploaded_video.name} ({uploaded_video.size / (1024*1024):.1f} MB)")

        # Analyze button
        if st.button("🔍 Analyze Video for Deepfake", type="primary", key="analyze_video_btn"):
            
            # Save uploaded video to temp file
            temp_path = save_uploaded_video(uploaded_video)
            
            try:
                # Progress bar and status
                progress_bar = st.progress(0)
                status_text = st.empty()
                
                def update_progress(step, total, message):
                    progress_bar.progress(step / total)
                    status_text.text(f"Step {step}/{total}: {message}")
                
                # Run prediction
                with st.spinner("Analyzing video... This may take a few minutes."):
                    result = predict_video(temp_path, progress_callback=update_progress)
                
                # Clear progress indicators
                progress_bar.empty()
                status_text.empty()
                
                # Display results
                if result['prediction'] == 'Error':
                    error_msg = result.get('error', 'Unknown error occurred')
                    st.error(f"❌ Analysis failed: {error_msg}")
                    
                    # Check for missing model files
                    if 'not found' in error_msg.lower():
                        st.warning("**Missing model file.** Make sure these files exist:")
                        st.code(
                            "detection_model/training/xception_model.h5\n"
                            "video_folder/lstm_deepfake_model.h5"
                        )
                        
                elif result['prediction'] == 'Uncertain':
                    st.warning("⚠️ **Uncertain** — Not enough faces detected in the video to make a reliable prediction.")
                    st.info(f"Frames analyzed: {result['frames_analyzed']} | Faces detected: {result['faces_detected']}")

                else:
                    # Success — show results
                    _display_video_results(result, uploaded_video.name)
                    
            finally:
                # Clean up temp file
                cleanup_temp_file(temp_path)


def _display_video_results(result, video_name):
    """Display video prediction results in a nice layout"""
    
    is_fake = result['prediction'] == 'Fake'
    
    # Main verdict
    if is_fake:
        st.error(f"🔴 **FAKE DETECTED** — This video appears to be a deepfake")
    else:
        st.success(f"🟢 **REAL** — This video appears to be authentic")
    
    # Metrics row
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric(
            label="Verdict",
            value=result['prediction'],
            delta=f"{result['confidence']:.1f}% confidence"
        )
    
    with col2:
        st.metric(
            label="CNN Score",
            value=f"{result['cnn_score']:.3f}",
            help="Xception frame-by-frame analysis (>0.5 = Fake)"
        )
    
    with col3:
        st.metric(
            label="LSTM Score",
            value=f"{result['lstm_score']:.3f}",
            help="Temporal sequence analysis (>0.5 = Fake)"
        )
    
    with col4:
        st.metric(
            label="Combined",
            value=f"{result['combined_score']:.3f}",
            help=f"Weighted: CNN({int(0.4*100)}%) + LSTM({int(0.6*100)}%)"
        )
    
    # Detailed breakdown
    with st.expander("📊 Detailed Analysis", expanded=True):
        
        detail_col1, detail_col2 = st.columns(2)
        
        with detail_col1:
            st.markdown("**Video Info:**")
            st.markdown(f"- **File:** {video_name}")
            st.markdown(f"- **Frames analyzed:** {result['frames_analyzed']}")
            st.markdown(f"- **Faces detected:** {result['faces_detected']}")
        
        with detail_col2:
            st.markdown("**Score Breakdown:**")
            
            # CNN score bar
            st.markdown("CNN (Frame Analysis):")
            cnn_color = "🔴" if result['cnn_score'] > 0.5 else "🟢"
            st.progress(min(result['cnn_score'], 1.0))
            st.caption(f"{cnn_color} {result['cnn_score']:.4f} — {'Leans Fake' if result['cnn_score'] > 0.5 else 'Leans Real'}")
            
            # LSTM score bar
            st.markdown("LSTM (Temporal Analysis):")
            lstm_color = "🔴" if result['lstm_score'] > 0.5 else "🟢"
            st.progress(min(result['lstm_score'], 1.0))
            st.caption(f"{lstm_color} {result['lstm_score']:.4f} — {'Leans Fake' if result['lstm_score'] > 0.5 else 'Leans Real'}")
        
        # Display thumbnail face if available
        if result['thumbnail'] is not None:
            st.markdown("**Sample Face Detected:**")
            st.image(result['thumbnail'], caption="First detected face from video", width=200)

# ----------------------------------------------------------------------------------------------------------------
# Tutorial Option
# ----------------------------------------------------------------------------------------------------------------

def tutorial_option():
    st.markdown(
            """
            ## Deepcatcher Demo - Prediction

            Welcome to the Deepcatcher Demo Prediction page! Here you can upload **images** and **videos** to get predictions on whether they are real or deepfake.

            ### Instructions:

            #### 📷 Image Detection:
            1. Select the **Image** tab from the Predict menu
            2. Upload one or more images (JPG, JPEG, PNG)
            3. View instant predictions for each image
            4. Save predictions to your history (requires login)

            #### 🎥 Video Detection:
            1. Select the **Video** tab from the Predict menu
            2. Upload a video file (MP4, AVI, MOV, MKV, WebM)
            3. Click **"Analyze Video for Deepfake"**
            4. Wait for the analysis (may take a few minutes)
            5. View detailed results including CNN score, LSTM score, and combined verdict

            ### How Video Detection Works:
            - **Xception CNN** analyzes individual frames for visual artifacts
            - **LSTM** analyzes the sequence of frames for temporal inconsistencies
            - Both scores are combined (CNN 40% + LSTM 60%) for the final verdict

            ### Note:
            - **Authentication**: To save predictions, you need to be logged in.
            - **Prediction Limit**: You can save up to 10 predictions.
            - **Video Size**: Larger videos take longer to analyze. Keep videos under 100MB for best results.

            ### Help Guide Video
            - Watch the video below to learn more about how to use the Deepcatcher Demo.
                
            """
        )

    # Display the video
    st.video("https://youtu.be/O3HEp2P_MAk")

    st.markdown(
        """
        ### Get Started:
        - Choose the **Predict Menu** option to get started with image or video predictions!
        """
    )

# ----------------------------------------------------------------------------------------------------------------

# Main Streamlit app
def main():
    '''
    Main function to run the Streamlit page
    '''
    st.title("Deepcatcher Demo")

    # Check the selected option of the sidebar
    if options == "Predict Menu":
        # Show the prediction main menu
        selected_option = option_menu(
            menu_title="Prediction Main Menu",
            options=["Image", "Video", "History"],
            icons=["camera", "camera-video", "clock"],
            menu_icon="cast",
            default_index=0,
            orientation="horizontal",
        )
        # Check the selected option of the menu
        if selected_option == "Image":
            predict_view()
        elif selected_option == "Video":
            video_predict_view()
        elif selected_option == "History":
            history_view()
    elif options == "Tutorial":
        # Show the tutorial option
        tutorial_option()
    else:
        st.error("Invalid option selected.")

if __name__ == '__main__':
    main()