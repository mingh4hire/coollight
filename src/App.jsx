import React, { useEffect, useRef, useState } from "react";

const OPENCV_SRC = "https://docs.opencv.org/4.x/opencv.js";

function loadOpenCv() {
  console.log(3233);
	return new Promise((resolve, reject) => {
		if (window.cv && window.cv.Mat) {
			resolve(window.cv);
			return;
		}

		const existing = document.querySelector(`script[src="${OPENCV_SRC}"]`);
		if (existing) {
			existing.addEventListener("load", () => resolve(window.cv));
			existing.addEventListener("error", reject);
			return;
		}

		const script = document.createElement("script");
		script.src = OPENCV_SRC;
		script.async = true;
		script.onload = () => resolve(window.cv);
		script.onerror = reject;
		document.body.appendChild(script);
	});
}

function rgbToHex(r, g, b) {
	const toHex = (v) => v.toString(16).padStart(2, "0");
	return `#${toHex(r)}${toHex(g)}${toHex(b)}`.toUpperCase();
}

function clamp(value, min, max) {
	return Math.max(min, Math.min(max, value));
}

function circularHueDistance(h1, h2) {
	const diff = Math.abs(h1 - h2);
	return Math.min(diff, 180 - diff);
}

function classifyColorFromHsv(h, s, v) {
	if (v >= 220 && s <= 40) {
		return { name: "White", rgb: [255, 255, 255] };
	}

	const candidates = [
		{ name: "Red", hue: 0, rgb: [255, 0, 0] },
		{ name: "Orange", hue: 15, rgb: [255, 140, 0] },
		{ name: "Green", hue: 60, rgb: [0, 255, 0] },
		{ name: "Blue", hue: 110, rgb: [0, 140, 255] }
	];

	let best = candidates[0];
	let bestScore = Infinity;
	candidates.forEach((candidate) => {
		const hueDistance = circularHueDistance(h, candidate.hue);
		const satPenalty = Math.max(0, 80 - s) * 0.3;
		const score = hueDistance + satPenalty;
		if (score < bestScore) {
			bestScore = score;
			best = candidate;
		}
	});

	return best;
}

 export default function App() {
  console.log('App component rendered');
	const videoRef = useRef(null);
	const overlayRef = useRef(null);
	const rafRef = useRef(null);
	const [refreshBlinkRate, setRefreshBlinkRate] = useState(null);
	const [refreshLastStates, setRefreshLastStates] = useState([]); // [{on:bool, time:number}]
	const [refreshColor, setRefreshColor] = useState(null);
	const [error, setError] = useState("");
	const [ready, setReady] = useState(false);

	useEffect(() => {
		let stream;
		let isMounted = true;

		const startCamera = async () => {
			try {
        const constraints = {
          audio: false,
          video: {
            facingMode: "environment",
            width: { ideal: 1280 },
            height: { ideal: 720 }
          }
        };

				try {
					stream = await navigator.mediaDevices.getUserMedia(constraints);
				} catch (err) {
					stream = await navigator.mediaDevices.getUserMedia({
						audio: false,
						video: { facingMode: "environment" }
					});
				}

				if (!isMounted) return;
				const video = videoRef.current;
				if (!video) return;
				video.srcObject = stream;
				await video.play();
			} catch (err) {
				setError("Camera access failed. Please allow camera permissions.");
			}
		};

		const init = async () => {
      console.log('Loading OpenCV...');
			await loadOpenCv();
			if (!isMounted) return;
            console.log('OpenCV loaded.');

			await startCamera();
			setReady(true);
		};
    console.log('Initializing app...');
		init();

		return () => {
			isMounted = false;
			if (rafRef.current) {
				cancelAnimationFrame(rafRef.current);
			}
			if (stream) {
				stream.getTracks().forEach((track) => track.stop());
			}
		};
	}, []);

	useEffect(() => {
		if (!ready) return;
		if (!window.cv || !window.cv.Mat) return;

		const cv = window.cv;
		const video = videoRef.current;
		const overlay = overlayRef.current;
		if (!video || !overlay) return;

		const ctx = overlay.getContext("2d");

		// Helper: Detect refresh button shape (two circular arrows)
		function detectRefreshShape(roi, cv) {
			// Heuristic: look for two large, nearly circular contours with a gap between them, and green/red color
			// For simplicity, look for a large contour with a "C" or horseshoe shape (arc with gap)
			// We'll use approxPolyDP to find arc-like contours
			const mask = new cv.Mat();
			// Only green/red hues
			cv.inRange(roi, new cv.Mat(roi.rows, roi.cols, roi.type(), [35, 80, 120, 0]), new cv.Mat(roi.rows, roi.cols, roi.type(), [90, 255, 255, 255]), mask); // green
			const mask2 = new cv.Mat();
			cv.inRange(roi, new cv.Mat(roi.rows, roi.cols, roi.type(), [0, 80, 120, 0]), new cv.Mat(roi.rows, roi.cols, roi.type(), [10, 255, 255, 255]), mask2); // red
			cv.bitwise_or(mask, mask2, mask);
			// Morph open to remove noise
			const kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, new cv.Size(7, 7));
			cv.morphologyEx(mask, mask, cv.MORPH_OPEN, kernel);
			// Find contours
			const contours = new cv.MatVector();
			const hierarchy = new cv.Mat();
			cv.findContours(mask, contours, hierarchy, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE);
			let best = null;
			for (let i = 0; i < contours.size(); ++i) {
				const cnt = contours.get(i);
				const arcLen = cv.arcLength(cnt, true);
				const approx = new cv.Mat();
				cv.approxPolyDP(cnt, approx, 0.08 * arcLen, true);
				// Look for arc-like shape: not too many points, not a full circle
				if (approx.rows >= 6 && approx.rows <= 18) {
					const rect = cv.boundingRect(cnt);
					if (rect.width > 30 && rect.height > 30) {
						// Check if it's not a full circle (gap in contour)
						if (arcLen < Math.PI * ((rect.width + rect.height) / 2)) {
							// Get mean color
							const maskSingle = new cv.Mat.zeros(roi.rows, roi.cols, cv.CV_8UC1);
							cv.drawContours(maskSingle, contours, i, new cv.Scalar(255), -1);
							const meanHsv = cv.mean(roi, maskSingle);
							maskSingle.delete();
							const [h, s, v] = meanHsv;
							let color = null;
							if (h > 35 && h < 90) color = 'Green';
							else if (h < 10 || h > 170) color = 'Red';
							if (color) {
								best = { rect, color, cnt: cnt.clone() };
								approx.delete();
								break;
							}
						}
					}
				}
				approx.delete();
			}
			contours.delete();
			hierarchy.delete();
			mask.delete();
			mask2.delete();
			kernel.delete();
			return best;
		}

		const processFrame = () => {
			if (video.readyState < 2) {
				rafRef.current = requestAnimationFrame(processFrame);
				return;
			}

			const width = video.videoWidth;
			const height = video.videoHeight;
			if (width === 0 || height === 0) {
				rafRef.current = requestAnimationFrame(processFrame);
				return;
			}

			if (overlay.width !== width || overlay.height !== height) {
				overlay.width = width;
				overlay.height = height;
			}

			const frame = new cv.Mat(height, width, cv.CV_8UC4);
			const cap = new cv.VideoCapture(video);
			cap.read(frame);

			const hsv = new cv.Mat();
			cv.cvtColor(frame, hsv, cv.COLOR_RGBA2RGB);
			cv.cvtColor(hsv, hsv, cv.COLOR_RGB2HSV);

			const roiY = Math.floor(height * 2 / 3);
			const roiHeight = height - roiY;
			const roiRect = new cv.Rect(0, roiY, width, roiHeight);
			const roi = hsv.roi(roiRect);

			const glowLower = new cv.Mat(roi.rows, roi.cols, roi.type(), [0, 80, 200, 0]);
			const glowUpper = new cv.Mat(roi.rows, roi.cols, roi.type(), [180, 255, 255, 255]);
			const glowMask = new cv.Mat();
			cv.inRange(roi, glowLower, glowUpper, glowMask);

			const coreLower = new cv.Mat(roi.rows, roi.cols, roi.type(), [0, 0, 230, 0]);
			const coreUpper = new cv.Mat(roi.rows, roi.cols, roi.type(), [180, 40, 255, 255]);
			const coreMask = new cv.Mat();
			cv.inRange(roi, coreLower, coreUpper, coreMask);

			const kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, new cv.Size(5, 5));
			cv.morphologyEx(glowMask, glowMask, cv.MORPH_OPEN, kernel);
			cv.morphologyEx(coreMask, coreMask, cv.MORPH_OPEN, kernel);

			const findBestCircle = (mask) => {
				const contours = new cv.MatVector();
				const hierarchy = new cv.Mat();
				cv.findContours(mask, contours, hierarchy, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE);

				let bestCircle = null;
				for (let i = 0; i < contours.size(); i += 1) {
					const contour = contours.get(i);
					const circle = cv.minEnclosingCircle(contour);
					const radius = circle.radius;
					if (radius < 2 || radius > 60) {
						contour.delete();
						continue;
					}
					if (!bestCircle || radius > bestCircle.radius) {
						bestCircle = { center: circle.center, radius };
					}
					contour.delete();
				}

				contours.delete();
				hierarchy.delete();
				return bestCircle;
			};

			let bestCircle = findBestCircle(glowMask);
			let usedGlow = true;
			if (!bestCircle) {
				bestCircle = findBestCircle(coreMask);
				usedGlow = false;
			}

			ctx.clearRect(0, 0, width, height);

			// --- Detect refresh button shape ---
			let refresh = detectRefreshShape(roi, cv);
			let refreshRect = null;
			let refreshDetected = false;
			let refreshDetectedColor = null;
			if (refresh) {
				refreshRect = refresh.rect;
				refreshDetected = true;
				refreshDetectedColor = refresh.color;
			}

			// --- Blinking detection for refresh ---
			const now = Date.now();
			if (typeof processFrame.lastRefreshBlinkUpdate === 'undefined' || now - processFrame.lastRefreshBlinkUpdate > 60) {
				processFrame.lastRefreshBlinkUpdate = now;
				setRefreshLastStates(prev => {
					const newStates = [...prev, { on: refreshDetected, time: now }];
					const cutoff = now - 5000;
					return newStates.filter(s => s.time >= cutoff);
				});
			}
			// Calculate blink rate (transitions per second)
			let refreshBlink = null;
			if (refreshLastStates.length > 2) {
				let transitions = 0;
				for (let i = 1; i < refreshLastStates.length; ++i) {
					if (refreshLastStates[i].on !== refreshLastStates[i - 1].on) transitions++;
				}
				const duration = (refreshLastStates[refreshLastStates.length - 1].time - refreshLastStates[0].time) / 1000;
				if (duration > 0) refreshBlink = transitions / (2 * duration);
			}
			if (refreshBlink !== refreshBlinkRate) setRefreshBlinkRate(refreshBlink);
			setRefreshColor(refreshDetectedColor);

			if (bestCircle) {
				const cx = Math.round(bestCircle.center.x);
				const cy = Math.round(bestCircle.center.y + roiY);
				const r = Math.round(bestCircle.radius);

				const centerX = clamp(cx, 0, width - 1);
				const centerY = clamp(cy, 0, height - 1);

				let label = "";
				let labelRgb = [255, 255, 255];

				if (usedGlow) {
					const circleMask = new cv.Mat.zeros(roi.rows, roi.cols, cv.CV_8UC1);
					cv.circle(circleMask, new cv.Point(cx, cy - roiY), r, new cv.Scalar(255), -1);
					const meanHsv = cv.mean(roi, circleMask);
					circleMask.delete();

					const [h, s, v] = meanHsv;
					const color = classifyColorFromHsv(h, s, v);
					label = color.name;
					labelRgb = color.rgb;
				} else {
					label = "White";
					labelRgb = [255, 255, 255];
				}

				const [lr, lg, lb] = labelRgb;
				const hex = rgbToHex(lr, lg, lb);

				ctx.strokeStyle = "#00FFB3";
				ctx.lineWidth = 3;
				ctx.beginPath();
				ctx.arc(centerX, centerY, r, 0, Math.PI * 2);
				ctx.stroke();

				const textX = Math.min(centerX + r + 12, width - 160);
				const textY = Math.max(centerY - r, 28);

				ctx.font = "18px Arial";
				ctx.fillStyle = hex;
				ctx.strokeStyle = "rgba(0,0,0,0.7)";
				ctx.lineWidth = 4;
				ctx.strokeText(label, textX, textY);
				ctx.fillText(label, textX, textY);

				ctx.fillStyle = hex;
				ctx.beginPath();
				ctx.arc(textX - 12, textY - 6, 6, 0, Math.PI * 2);
				ctx.fill();
			}

			// Draw refresh button shape
			if (refresh && refreshRect) {
				ctx.save();
				ctx.strokeStyle = refreshDetectedColor === 'Green' ? '#00FF00' : '#FF3333';
				ctx.lineWidth = 4;
				ctx.beginPath();
				ctx.rect(refreshRect.x, refreshRect.y + roiY, refreshRect.width, refreshRect.height);
				ctx.stroke();
				ctx.font = '18px Arial';
				ctx.fillStyle = refreshDetectedColor === 'Green' ? '#00FF00' : '#FF3333';
				ctx.strokeStyle = 'rgba(0,0,0,0.7)';
				ctx.lineWidth = 3;
				ctx.strokeText(refreshDetectedColor, refreshRect.x, refreshRect.y + roiY - 8);
				ctx.fillText(refreshDetectedColor, refreshRect.x, refreshRect.y + roiY - 8);
				if (refreshBlinkRate !== null) {
					const blinkText = `Blink: ${refreshBlinkRate.toFixed(2)} Hz`;
					ctx.strokeText(blinkText, refreshRect.x, refreshRect.y + roiY + refreshRect.height + 24);
					ctx.fillText(blinkText, refreshRect.x, refreshRect.y + roiY + refreshRect.height + 24);
				}
				ctx.restore();
			}

			frame.delete();
			hsv.delete();
			roi.delete();
			glowLower.delete();
			glowUpper.delete();
			glowMask.delete();
			coreLower.delete();
			coreUpper.delete();
			coreMask.delete();
			kernel.delete();

			rafRef.current = requestAnimationFrame(processFrame);
		};

		rafRef.current = requestAnimationFrame(processFrame);

		return () => {
			if (rafRef.current) {
				cancelAnimationFrame(rafRef.current);
			}
		};
 	}, [ready]);

	// Take and download a picture every 5 seconds
	useEffect(() => {
		if (!ready) return;
		const interval = setInterval(() => {
			const video = videoRef.current;
			if (!video || video.videoWidth === 0 || video.videoHeight === 0) return;
			const canvas = document.createElement('canvas');
			canvas.width = video.videoWidth;
			canvas.height = video.videoHeight;
			const ctx = canvas.getContext('2d');
			ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
			canvas.toBlob((blob) => {
				if (!blob) return;
				const url = URL.createObjectURL(blob);
				const a = document.createElement('a');
				a.href = url;
				a.download = `capture_${Date.now()}.png`;
				document.body.appendChild(a);
				a.click();
				setTimeout(() => {
					document.body.removeChild(a);
					URL.revokeObjectURL(url);
				}, 100);
			}, 'image/png');
		}, 5000);
		return () => clearInterval(interval);
	}, [ready]);

	return (
		<div className="app" style={{ position: "relative", width: "100vw", height: "100vh", background: "#111" }}>
			<video
				ref={videoRef}
				style={{ position: "absolute", top: 0, left: 0, width: "100%", height: "100%", objectFit: "cover", zIndex: 1 }}
				playsInline
				muted
				autoPlay
			/>
			<canvas
				ref={overlayRef}
				style={{ position: "absolute", top: 0, left: 0, width: "100%", height: "100%", pointerEvents: "none", zIndex: 2 }}
			/>
			{error && (
				<div style={{ position: "absolute", top: 20, left: 0, right: 0, color: "#fff", background: "rgba(200,0,0,0.7)", padding: 12, zIndex: 10, textAlign: "center" }}>
					{error}
				</div>
			)}
		</div>
	);
}
