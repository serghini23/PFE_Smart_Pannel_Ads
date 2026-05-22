import React, { useRef, useState, useEffect } from "react";

function App() {
  const videoRef = useRef(null);
  const canvasRef = useRef(null);

  const [gender, setGender] = useState("");
  const [ads, setAds] = useState([]);

  // Start webcam
  useEffect(() => {
    navigator.mediaDevices.getUserMedia({ video: true })
      .then(stream => {
        videoRef.current.srcObject = stream;
      });
  }, []);

  // Capture frame every 2 seconds
  useEffect(() => {
    const interval = setInterval(() => {
      captureAndSend();
    }, 2000);

    return () => clearInterval(interval);
  }, []);

  const captureAndSend = async () => {
    const canvas = canvasRef.current;
    const video = videoRef.current;

    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;

    const ctx = canvas.getContext("2d");
    ctx.drawImage(video, 0, 0);

    canvas.toBlob(async (blob) => {
      const formData = new FormData();
      formData.append("image", blob, "frame.jpg");

      try {
        const res = await fetch("http://127.0.0.1:5000/predict", {
          method: "POST",
          body: formData
        });

        const data = await res.json();
        setGender(data.gender);
        setAds(data.ads);
      } catch (err) {
        console.log("Error:", err);
      }
    }, "image/jpeg");
  };

  return (
    <div style={{ textAlign: "center" }}>
      <h1>AI Gender Ads System</h1>

      <video ref={videoRef} autoPlay width="400" />

      <canvas ref={canvasRef} style={{ display: "none" }} />

      <h2>Gender: {gender}</h2>

      <div style={{ display: "flex", justifyContent: "center", gap: "20px" }}>
        {ads.map((ad, index) => (
          <div key={index} style={{ border: "1px solid gray", padding: "10px" }}>
            <img
              src={`http://127.0.0.1:5000/static/${ad.img}`}
              alt={ad.name}
              width="150"
            />
            <p>{ad.name}</p>
          </div>
        ))}
      </div>
    </div>
  );
}

export default App;