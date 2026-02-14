import React, { useEffect, useRef, useState } from "react";

const OPENCV_SRC = "https://docs.opencv.org/4.x/opencv.js";

function loadOpenCv() {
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
	const videoRef = useRef(null);
	const overlayRef = useRef(null);
	const rafRef = useRef(null);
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
						facingMode: { exact: "environment" },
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
			await loadOpenCv();
			if (!isMounted) return;
			await startCamera();
			setReady(true);
		};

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

			// Find best circle (for glowing light)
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

			// Detect refresh icon (double arc) in bottom third
			const detectRefreshIcon = () => {
				// Only look for green/red in bottom third
				// We'll use a mask for green and red, then look for contours with arc-like shape
				// HSV for green: h~60, s>80, v>120; for red: h~0 or h~170+, s>80, v>120
				const greenLower = new cv.Mat(roi.rows, roi.cols, roi.type(), [40, 80, 120, 0]);
				const greenUpper = new cv.Mat(roi.rows, roi.cols, roi.type(), [90, 255, 255, 255]);
				const greenMask = new cv.Mat();
				cv.inRange(roi, greenLower, greenUpper, greenMask);

				const redLower1 = new cv.Mat(roi.rows, roi.cols, roi.type(), [0, 80, 120, 0]);
				const redUpper1 = new cv.Mat(roi.rows, roi.cols, roi.type(), [10, 255, 255, 255]);
				const redLower2 = new cv.Mat(roi.rows, roi.cols, roi.type(), [170, 80, 120, 0]);
				const redUpper2 = new cv.Mat(roi.rows, roi.cols, roi.type(), [180, 255, 255, 255]);
				const redMask1 = new cv.Mat();
				const redMask2 = new cv.Mat();
				cv.inRange(roi, redLower1, redUpper1, redMask1);
				cv.inRange(roi, redLower2, redUpper2, redMask2);
				const redMask = new cv.Mat();
				cv.add(redMask1, redMask2, redMask);

				// Combine masks for easier processing
				const maskList = [
					{ mask: greenMask, color: "Green", rgb: [0,255,0] },
					{ mask: redMask, color: "Red", rgb: [255,0,0] }
				];
				let found = null;
				for (const { mask, color, rgb } of maskList) {
					// Clean up mask
					cv.morphologyEx(mask, mask, cv.MORPH_OPEN, kernel);
					// Find contours
					const contours = new cv.MatVector();
					const hierarchy = new cv.Mat();
					cv.findContours(mask, contours, hierarchy, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE);
					for (let i = 0; i < contours.size(); i++) {
						const contour = contours.get(i);
						const arcLength = cv.arcLength(contour, true);
						const area = cv.contourArea(contour);
						if (area < 80 || area > 2000) {
							contour.delete();
							continue;
						}
						// Approximate contour to reduce points
						const approx = new cv.Mat();
						cv.approxPolyDP(contour, approx, 0.08 * arcLength, true);
						// Heuristic: if shape is arc-like (not a full circle, not a line)
						if (approx.rows >= 6 && approx.rows <= 18) {
							// Get bounding rect
							const rect = cv.boundingRect(contour);
							// Only consider in bottom 1/3
							if (rect.y > roi.rows * 0.2) {
								found = { rect, color, rgb };
								approx.delete();
								contour.delete();
								break;
							}
						}
						approx.delete();
						contour.delete();
					}
					contours.delete();
					hierarchy.delete();
					if (found) break;
				}
				// Cleanup
				greenLower.delete(); greenUpper.delete(); greenMask.delete();
				redLower1.delete(); redUpper1.delete(); redLower2.delete(); redUpper2.delete();
				redMask1.delete(); redMask2.delete(); redMask.delete();
				return found;
			};

			let bestCircle = findBestCircle(glowMask);
			let usedGlow = true;
			if (!bestCircle) {
				bestCircle = findBestCircle(coreMask);
				usedGlow = false;
			}


				ctx.clearRect(0, 0, width, height);

				// Draw main glowing/circular light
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

				// Draw refresh icon detection (bottom third, green/red arc)
				const refresh = detectRefreshIcon();
				if (refresh) {
					const { rect, color, rgb } = refresh;
					const x = rect.x + rect.width / 2;
					const y = rect.y + rect.height / 2 + roiY;
					const r = Math.max(rect.width, rect.height) / 2 + 8;
					ctx.save();
					ctx.strokeStyle = color === "Green" ? "#00FF00" : "#FF3333";
					ctx.lineWidth = 4;
					ctx.beginPath();
					ctx.arc(x, y, r, 0, Math.PI * 2);
					ctx.stroke();
					ctx.restore();
					ctx.font = "bold 18px Arial";
					ctx.fillStyle = rgbToHex(...rgb);
					ctx.strokeStyle = "rgba(0,0,0,0.7)";
					ctx.lineWidth = 4;
					ctx.strokeText(color + " Refresh", x + r + 10, y);
					ctx.fillText(color + " Refresh", x + r + 10, y);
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

	return (
		<div className="app" style={{ position: "relative", width: "100vw", height: "100vh", background: "#111" }}>
			{error && (
				<div style={{ color: "red", position: "absolute", top: 20, left: 20, zIndex: 10 }}>{error}</div>
			)}
			<video
				ref={videoRef}
				style={{
					width: "100vw",
					height: "100vh",
					objectFit: "cover",
					position: "absolute",
					top: 0,
					left: 0,
					zIndex: 1,
				}}
				playsInline
				muted
				autoPlay
			/>
			<canvas
				ref={overlayRef}
				style={{
					position: "absolute",
					top: 0,
					left: 0,
					width: "100vw",
					height: "100vh",
					pointerEvents: "none",
					zIndex: 2,
				}}
			/>
		</div>
	);
}
