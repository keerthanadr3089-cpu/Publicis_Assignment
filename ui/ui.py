import streamlit as st
import requests
from PIL import Image

API_URL = "http://127.0.0.1:8001/search"

st.set_page_config(page_title="AI Image Search", layout="wide")

st.title("AI-Powered Image Search")
st.write("Search images using natural language")

query = st.text_input("Enter your query:")

top_k = st.slider("Number of results", 1, 10, 5)

if st.button("Search"):

    if not query:
        st.warning("Please enter a query")
    else:
        with st.spinner("Searching..."):

            response = requests.post(API_URL, json={
                "query": query,
                "top_k": top_k
            })

            if response.status_code == 200:
                data = response.json()

                results = data["results"]

                st.success(f"Found {len(results)} results")

            
                for r in results:
                    col1, col2 = st.columns([1, 2])

                    with col1:
                        try:
                            image = Image.open(r["image_path"])
                            st.image(image, use_column_width=True)
                        except:
                            st.error("Image not found")

                    with col2:
                        st.write(f"**Score:** {r['score']:.4f}")
                        st.write(f"**Explanation:** {r['explanation']}")

                    st.markdown("---")

            else:
                st.error("API Error")