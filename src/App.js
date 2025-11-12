import React from 'react';
import { BrowserRouter as Router, Routes, Route } from 'react-router-dom';
import Navbar from './components/Navbar';
import AboutProject from './pages/AboutProject';
import Team from './pages/Team';
import DataForm from './pages/DataForm';
import Output from './pages/Output';
import './App.css';

function App() {
  return (
    <Router>
      <Navbar />
      <Routes>
        <Route path="/" element={<AboutProject />} />
        <Route path="/team" element={<Team />} />
        <Route path="/data-form" element={<DataForm />} />
        <Route path="/output" element={<Output />} />
      </Routes>
    </Router>
  );
}

export default App;
