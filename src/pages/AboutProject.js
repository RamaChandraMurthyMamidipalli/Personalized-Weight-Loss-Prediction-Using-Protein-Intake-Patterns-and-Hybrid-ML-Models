import React from 'react';

export default function AboutProject() {
  return (
    <div className="page">
      <h1>About Our Project</h1>
      <p>
        Our research project <b>"A Hybrid Machine Learning Framework for Personalized Weight Loss through Protein Intake Pattern Analysis"</b>
        aims to deliver adaptive, AI-driven dietary recommendations for individuals by analyzing protein consumption patterns.
      </p>

      <h2 style={{ marginTop: "25px" }}>Objectives</h2>
      <ul>
        <li>To predict optimal protein intake using machine learning and deep learning models.</li>
        <li>To improve sustainability in weight loss through personalized dietary analysis.</li>
        <li>To integrate user-specific parameters such as BMI, diet type, and activity level.</li>
      </ul>

      <h2 style={{ marginTop: "25px" }}>Key Technologies</h2>
      <ul>
        <li>Random Forest GAN (RFGAN)</li>
        <li>Preference-Aware Inverse Optimization (PAIO)</li>
        <li>Hierarchical Clustering with Multi-Layer Perceptron (HCMLP)</li>
      </ul>
    </div>
  );
}
