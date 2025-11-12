import React from 'react';
import { Link } from 'react-router-dom';
import './Navbar.css';

export default function Navbar() {
  return (
    <nav className="navbar">
      <div className="logo">Protein Intake Framework</div>
      <div className="nav-links">
        <Link to="/">About Project</Link>
        <Link to="/team">Team</Link>
        <Link to="/data-form">Data Form</Link>
        <Link to="/output">Output</Link>
      </div>
    </nav>
  );
}
