import React, { useState } from 'react';

export default function DataForm() {
  const [formData, setFormData] = useState({
    age: '',
    gender: '',
    calories: '',
    carbs: '',
    fat: '',
    bmi: '',
    activity: '',
    dietType: ''
  });

  const handleChange = e => {
    setFormData({ ...formData, [e.target.name]: e.target.value });
  };

  const handleSubmit = async (e) => {
  e.preventDefault();

  const payload = {
    age: formData.age,
    gender: formData.gender,
    bmi: formData.bmi,
    activity_level: formData.activity,
    diet_type: formData.dietType,
    total_calories: formData.calories,
    total_fat: formData.fat,
    total_carbs: formData.carbs,
  };

  try {
    const res = await fetch("http://127.0.0.1:5000/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });

    const data = await res.json();
    alert(`✅ Recommended Protein: ${data.recommended_protein} g/day`);
  } catch (err) {
    console.error(err);
    alert("❌ Server Error — check Flask backend.");
  }
};

  return (
    <div className="page">
      <h1>User Data Collection Form</h1>
      <form onSubmit={handleSubmit} className="form-container">
        <label>Age</label>
        <input type="number" name="age" onChange={handleChange} required />

        <label>Gender</label>
        <select name="gender" onChange={handleChange} required>
          <option value="">Select</option>
          <option>Male</option>
          <option>Female</option>
        </select>

        <label>Calories (kcal)</label>
        <input type="number" name="calories" onChange={handleChange} required />

        <label>Carbohydrates (grams)</label>
        <input type="number" name="carbs" onChange={handleChange} required />

        <label>Fat (grams)</label>
        <input type="number" name="fat" onChange={handleChange} required />

        <label>BMI</label>
        <input type="number" step="0.1" name="bmi" onChange={handleChange} required />

        <label>Activity Level</label>
        <select name="activity" onChange={handleChange} required>
          <option value="">Select</option>
          <option>Low</option>
          <option>Medium</option>
          <option>High</option>
        </select>

        <label>Diet Type</label>
        <select name="dietType" onChange={handleChange} required>
          <option value="">Select</option>
          <option>Balanced</option>
          <option>Keto</option>
          <option>Vegan</option>
          <option>High-Protein</option>
        </select>

        <button type="submit" className="btn-submit">Submit</button>
      </form>
    </div>
  );
}
