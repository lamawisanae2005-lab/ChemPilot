
import streamlit as st
import pandas as pd
import json
import joblib
from pathlib import Path
from rdkit import Chem
from rdkit.Chem import Descriptors, Lipinski, rdMolDescriptors, Draw, AllChem
from streamlit_ketcher import st_ketcher
import streamlit.components.v1 as components
from rdkit import DataStructs
from io import BytesIO
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image
)
from reportlab.lib.styles import getSampleStyleSheet
@st.cache_resource
def load_qsar_model():
    model_path = Path(__file__).with_name(
        "chempilot_qsar_model.joblib"
    )

    bundle = joblib.load(model_path)

    return bundle["model"], bundle["feature_names"]


qsar_model, qsar_features = load_qsar_model()
st.set_page_config(page_title="ChemPilot", page_icon="🧪", layout="wide")

st.title("🧪 ChemPilot")
st.subheader("Molecular Modeling & Chemical Data Science")
st.write("An intelligent cheminformatics platform powered by Python and RDKit.")

def analyze(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None, None

    data = {
        "Molecular Weight (g/mol)": round(Descriptors.MolWt(mol), 2),
        "LogP": round(Descriptors.MolLogP(mol), 4),
        "Molecular Formula": rdMolDescriptors.CalcMolFormula(mol),
        "Number of Heavy Atoms": mol.GetNumHeavyAtoms(),
        "Number of Rings": rdMolDescriptors.CalcNumRings(mol),
        "TPSA (Å²)": round(Descriptors.TPSA(mol), 2),
        "HBD": Lipinski.NumHDonors(mol),
        "HBA": Lipinski.NumHAcceptors(mol),
        "Rotatable Bonds": rdMolDescriptors.CalcNumRotatableBonds(mol)
    }
    return mol, data

def show_3d(smiles):
    mol = Chem.MolFromSmiles(smiles)
    mol = Chem.AddHs(mol)

    status = AllChem.EmbedMolecule(mol, randomSeed=42)
    if status != 0:
        st.warning("Could not generate a 3D conformation.")
        return

    AllChem.MMFFOptimizeMolecule(mol, maxIters=200)
    mol_block = Chem.MolToMolBlock(mol)

    html = f"""
    <div id="viewer" style="width:100%;height:450px;position:relative;"></div>
    <script src="https://3Dmol.org/build/3Dmol-min.js"></script>
    <script>
    const element = document.getElementById('viewer');
    const viewer = $3Dmol.createViewer(element, {{backgroundColor: 'white'}});
    const molData = {json.dumps(mol_block)};
    viewer.addModel(molData, 'mol');
    viewer.setStyle({{stick: {{radius: 0.18}}, sphere: {{scale: 0.25}}}});
    viewer.zoomTo();
    viewer.render();
    </script>
    """
    components.html(html, height=470)

def predict_solubility(smiles):
    mol = Chem.MolFromSmiles(smiles)

    if mol is None:
        return None

    descriptors = {
        "Molecular Weight": Descriptors.MolWt(mol),
        "LogP": Descriptors.MolLogP(mol),
        "TPSA": Descriptors.TPSA(mol),
        "HBD": Lipinski.NumHDonors(mol),
        "HBA": Lipinski.NumHAcceptors(mol),
        "Rotatable Bonds": rdMolDescriptors.CalcNumRotatableBonds(mol),
        "Number of Rings": rdMolDescriptors.CalcNumRings(mol),
        "Fraction Csp3": rdMolDescriptors.CalcFractionCSP3(mol),
        "Aromatic Rings": rdMolDescriptors.CalcNumAromaticRings(mol)
    }

    input_data = pd.DataFrame(
        [[descriptors[name] for name in qsar_features]],
        columns=qsar_features
    )

    prediction = qsar_model.predict(input_data)[0]

    return prediction
def solubility_interpretation(data, predicted_logS):

    explanations = []

    logp = data["LogP"]
    tpsa = data["TPSA (Å²)"]
    mw = data["Molecular Weight (g/mol)"]
    hbd = data["HBD"]
    hba = data["HBA"]

    if logp > 3:
        explanations.append(
            "High LogP indicates strong lipophilicity, "
            "which may reduce aqueous solubility."
        )
    elif logp < 0:
        explanations.append(
            "Negative LogP suggests a preference "
            "for aqueous environments."
        )
    else:
        explanations.append(
            "Moderate LogP indicates balanced lipophilic "
            "and hydrophilic characteristics."
        )

    if tpsa > 100:
        explanations.append(
            "High TPSA may contribute to polarity "
            "and stronger interactions with water."
        )
    else:
        explanations.append(
            "Relatively low TPSA indicates limited "
            "polar surface area."
        )

    explanations.append(
        f"The molecule has {hbd} hydrogen bond donors "
        f"and {hba} hydrogen bond acceptors."
    )

    explanations.append(
        f"The QSAR model predicts LogS = {predicted_logS:.3f}."
    )

    explanations.append(
        f"Molecular weight is {mw:.2f} g/mol."
    )

    return explanations
def lipinski(data):
    violations = 0
    violations += data["Molecular Weight (g/mol)"] > 500
    violations += data["LogP"] > 5
    violations += data["HBD"] > 5
    violations += data["HBA"] > 10
    return int(violations)

def molecular_similarity(smiles1, smiles2):
    mol1 = Chem.MolFromSmiles(smiles1)
    mol2 = Chem.MolFromSmiles(smiles2)

    if mol1 is None or mol2 is None:
        return None

    fp1 = rdMolDescriptors.GetMorganFingerprintAsBitVect(
        mol1, radius=2, nBits=2048
    )
    fp2 = rdMolDescriptors.GetMorganFingerprintAsBitVect(
        mol2, radius=2, nBits=2048
    )

    similarity = DataStructs.TanimotoSimilarity(fp1, fp2)

    return round(similarity * 100, 2)


def scientific_interpretation(data):
    explanations = []

    mw = data["Molecular Weight (g/mol)"]
    logp = data["LogP"]
    tpsa = data["TPSA (Å²)"]
    hbd = data["HBD"]
    hba = data["HBA"]

    if mw <= 300:
        explanations.append("Molecular Weight: Relatively low molecular mass.")
    elif mw <= 500:
        explanations.append("Molecular Weight: Within the common Lipinski threshold.")
    else:
        explanations.append("Molecular Weight: Above 500 g/mol; this may limit oral drug absorption.")

    if logp < 0:
        explanations.append("LogP: Negative value indicates preference for aqueous environments.")
    elif logp <= 5:
        explanations.append("LogP: Within the common Lipinski range, suggesting moderate lipophilicity.")
    else:
        explanations.append("LogP: High lipophilicity; this may reduce aqueous solubility.")

    if tpsa < 60:
        explanations.append("TPSA: Relatively low polar surface area.")
    elif tpsa <= 140:
        explanations.append("TPSA: Moderate polar surface area; many orally absorbed drugs fall within this range.")
    else:
        explanations.append("TPSA: High polar surface area; passive membrane permeability may be limited.")

    explanations.append(f"HBD: {hbd} hydrogen-bond donor(s).")
    explanations.append(f"HBA: {hba} hydrogen-bond acceptor(s).")

    return explanations

def generate_pdf_report(smiles, mol, data, predicted_logS):
    buffer = BytesIO()

    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        title="ChemPilot Scientific Report"
    )

    styles = getSampleStyleSheet()
    story = []

    story.append(Paragraph(
        "ChemPilot - Scientific Molecular Report",
        styles["Title"]
    ))
    story.append(Spacer(1, 15))
    

    story.append(Paragraph(
        "<b>Molecular SMILES:</b> " + smiles,
        styles["Normal"]
    ))
    story.append(Spacer(1, 15))
   
    # 2D Molecular Structure
    mol_image = Draw.MolToImage(mol, size=(500, 350))

    image_buffer = BytesIO()
    mol_image.save(image_buffer, format="PNG")
    image_buffer.seek(0)

    story.append(Paragraph(
        "2D Molecular Structure",
        styles["Heading2"]
    ))

    story.append(Image(image_buffer, width=250, height=175))
    story.append(Spacer(1, 15))

    story.append(Paragraph(
        "1. Molecular Descriptors",
        styles["Heading2"]
    ))

    table_data = [["Descriptor", "Calculated Value"]]

    for name, value in data.items():
        table_data.append([name, str(value)])

    table = Table(table_data, colWidths=[260, 180])
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#263B55")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("PADDING", (0, 0), (-1, -1), 8),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
    ]))

    story.append(table)
    story.append(Spacer(1, 20))

    story.append(Paragraph(
        "2. QSAR Solubility Prediction",
        styles["Heading2"]
    ))

    story.append(Paragraph(
        f"Predicted LogS: {predicted_logS:.3f} mol/L",
        styles["Normal"]
    ))

    if predicted_logS >= -1:
        solubility_class = "High aqueous solubility"
    elif predicted_logS >= -3:
        solubility_class = "Moderate aqueous solubility"
    else:
        solubility_class = "Low aqueous solubility"

    story.append(Paragraph(
        f"Solubility classification: {solubility_class}",
        styles["Normal"]
    ))

    story.append(Spacer(1, 10))

    story.append(Paragraph(
        "QSAR Scientific Intelligence",
        styles["Heading3"]
    ))

    for explanation in solubility_interpretation(data, predicted_logS):
        story.append(Paragraph(
            "• " + explanation,
            styles["Normal"]
        ))
        story.append(Spacer(1, 6))

    story.append(Spacer(1, 15))

    story.append(Paragraph(
        "3. QSAR Model Performance",
        styles["Heading2"]
    ))

    performance_data = [
        ["Evaluation Metric", "Value"],
        ["R² Score", "0.865"],
        ["RMSE", "0.798"],
        ["MAE", "0.548"],
        ["Test Set", "226 molecules"]
    ]

    performance_table = Table(
        performance_data,
        colWidths=[260, 180]
    )

    performance_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#263B55")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("PADDING", (0, 0), (-1, -1), 8),
    ]))

    story.append(performance_table)
    story.append(Spacer(1, 15))
    story.append(Paragraph(
        "Calculation software: RDKit",
        styles["Normal"]
    ))

    story.append(Paragraph(
        "Note: These are computational results, "
        "not experimental measurements or proof of drug activity.",
        styles["Italic"]
    ))

    doc.build(story)
    buffer.seek(0)

    return buffer.getvalue()


tab1, tab2, tab3, tab4 = st.tabs([
    "🧬 Molecular Analysis",
    "⚖️ Molecular Comparison",
    "🔬 Molecular Similarity",
    "🤖 ChemPilot AI Chat"
])


with tab1:
    st.header("Molecular Structure & Analysis")
    st.write("Draw a molecule or enter its SMILES representation.")

    default_smiles = st.text_input("SMILES:", "CCO")

    st.markdown("**Or draw/edit your molecule below:**")
    try:
        edited_smiles = st_ketcher(default_smiles) or default_smiles
    except Exception as e:
        st.warning("Structure editor unavailable. You can still use the SMILES field.")
        edited_smiles = default_smiles

    if st.button("Analyze Molecule", type="primary"):
        mol, data = analyze(edited_smiles)

        if mol is None:
            st.error("Invalid SMILES. Please check your structure.")
        else:
            st.success("Molecular analysis completed!")

            st.subheader("2D Molecular Structure")
            st.image(Draw.MolToImage(mol, size=(500, 350)),
                     caption="2D structure")

            st.subheader("Molecular Descriptors")
            st.dataframe(
                pd.DataFrame(list(data.items()),
                             columns=["Descriptor", "Value"]),
                hide_index=True,
                use_container_width=True
            )
            
            st.subheader("🧠 Scientific Interpretation")

            interpretations = scientific_interpretation(data)

            for explanation in interpretations:
                st.write("• " + explanation)
            
            st.divider()

            st.subheader("QSAR Solubility Prediction")
           
            st.markdown("### QSAR Model Performance")

            col1, col2, col3 = st.columns(3)

            col1.metric("R² Score", "0.865")
            col2.metric("RMSE", "0.798")
            col3.metric("MAE", "0.548")

            st.caption(
                "Performance evaluated on an independent "
                "test set of 226 molecules."
            )

            predicted_logS = predict_solubility(edited_smiles)

            if predicted_logS is not None:
                st.metric(
                    "Predicted LogS (mol/L)",
                    f"{predicted_logS:.3f}"
                )

                if predicted_logS >= -1:
                    st.success("High aqueous solubility")
                elif predicted_logS >= -3:
                    st.info("Moderate aqueous solubility")
                else:
                    st.warning("Low aqueous solubility")
                
                st.subheader("Scientific Intelligence")

                explanations = solubility_interpretation(
                    data, predicted_logS
                )

                for explanation in explanations:
                    st.write("• " + explanation)
                st.caption(
                    "Prediction generated using ChemPilot "
                    "Random Forest QSAR model."
                )
            st.subheader("Lipinski Rule of Five")
            violations = lipinski(data)
            st.write(f"Number of violations: {violations} / 4")
            if violations == 0:
                st.success("No Lipinski violations.")
            else:
                st.warning(f"{violations} Lipinski violation(s).")
            violations = lipinski(data)
            st.write(f"Number of violations: {violations} / 4")
            if violations == 0:
                st.success("No Lipinski violations.")
            else:
                st.warning(f"{violations} Lipinski violation(s).")

            st.subheader("3D Molecular Visualization")
            show_3d(edited_smiles)
            
            st.subheader("📄 Scientific PDF Report")

            pdf_report = generate_pdf_report(
                edited_smiles,
                mol,
                data,
                predicted_logS
            )

            st.download_button(
                label="Download Scientific Report (PDF)",
                data=pdf_report,
                file_name="ChemPilot_Scientific_Report.pdf",
                mime="application/pdf"
            )


with tab2:
    st.header("Compare Two Molecules")

    smiles1 = st.text_input(
        "Molecule 1 - SMILES",
        "CC(=O)Oc1ccccc1C(=O)O"
    )
    smiles2 = st.text_input(
        "Molecule 2 - SMILES",
        "CC(=O)Nc1ccc(O)cc1"
    )

    if st.button("Compare Molecules", type="primary"):
        mol1, data1 = analyze(smiles1)
        mol2, data2 = analyze(smiles2)

        if mol1 is None or mol2 is None:
            st.error("One or both SMILES are invalid.")
        else:
            comparison = pd.DataFrame({
                "Descriptor": list(data1.keys()),
                "Molecule 1": list(data1.values()),
                "Molecule 2": list(data2.values())
            })
            st.dataframe(comparison, hide_index=True,
                         use_container_width=True)

            col1, col2 = st.columns(2)
            with col1:
                st.image(Draw.MolToImage(mol1), caption="Molecule 1")
            with col2:
                st.image(Draw.MolToImage(mol2), caption="Molecule 2")

with tab3:
    st.header("Molecular Fingerprints & Similarity")

    st.write(
        "Compare two molecular structures using "
        "Morgan fingerprints and Tanimoto similarity."
    )

    mol_smiles1 = st.text_input(
        "First molecule - SMILES",
        value="CCO",
        key="similarity_mol1"
    )

    mol_smiles2 = st.text_input(
        "Second molecule - SMILES",
        value="CCCO",
        key="similarity_mol2"
    )

    if st.button("Calculate Similarity", type="primary"):
        similarity = molecular_similarity(
            mol_smiles1,
            mol_smiles2
        )

        if similarity is None:
            st.error("Invalid SMILES. Please check both molecules.")
        else:
            st.success("Similarity calculated successfully!")

            st.metric(
                "Tanimoto Similarity",
                f"{similarity}%"
            )

            st.progress(similarity / 100)

            st.info(
                "This value measures structural fingerprint "
                "similarity. It does not directly measure "
                "biological or pharmacological activity."
            )

with tab4:
    st.header("🤖 Chat with ChemPilot")
    st.write(
        "Ask scientific questions about chemistry, "
        "molecular properties, QSAR and cheminformatics."
    )

    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    for message in st.session_state.chat_history:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    user_question = st.chat_input(
        "Ask ChemPilot a scientific question..."
    )

    if user_question:
        st.session_state.chat_history.append({
            "role": "user",
            "content": user_question
        })

        with st.chat_message("user"):
            st.markdown(user_question)

        with st.chat_message("assistant"):
            with st.spinner("ChemPilot is thinking..."):
                try:
                    from google import genai

                    api_key = st.secrets["GEMINI_API_KEY"]
                    client = genai.Client(api_key=api_key)

                    system_prompt = """
                    You are ChemPilot, a scientific AI assistant
                    specialized in chemistry, cheminformatics,
                    molecular modeling and QSAR.

                    Answer scientifically and clearly.
                    Never invent experimental results or molecular
                    predictions. Distinguish computational estimates
                    from experimental measurements.
                    """

                    conversation = system_prompt + "\n\n"

                    for msg in st.session_state.chat_history:
                        conversation += (
                            msg["role"] + ": "
                            + msg["content"] + "\n"
                        )

                    response = client.models.generate_content(
                        model="gemini-3.5-flash-lite",
                        contents=conversation
                    )

                    answer = response.text
                    st.markdown(answer)

                    st.session_state.chat_history.append({
                        "role": "assistant",
                        "content": answer
                    })

                except Exception as e:
                    st.error(f"Gemini error: {e}")

st.divider()
st.caption("ChemPilot | RDKit • Python • Molecular Data Science")
