# Vietnamese NLU Service - PlantUML Documentation

This directory contains comprehensive PlantUML diagrams documenting the architecture, workflow, and processing of the Vietnamese NLU Service.

## 📊 Available Diagrams

### 1. **Architecture Overview** (`architecture_overview.puml`)
- **Purpose**: High-level system architecture showing all components and their relationships
- **Shows**: API layer, core services, NLU processing, data layer, configuration, and storage
- **Use Case**: Understanding the overall system structure and component interactions

### 2. **Processing Workflow** (`processing_workflow.puml`)
- **Purpose**: Detailed sequence diagram showing request processing flow
- **Shows**: Single text processing, batch processing, caching, error handling
- **Use Case**: Understanding how requests flow through the system step-by-step

### 3. **Class Diagram** (`class_diagram.puml`)
- **Purpose**: Detailed class structure with methods, properties, and relationships
- **Shows**: All classes from API models to core services with inheritance and dependencies
- **Use Case**: Code structure understanding and development reference

### 4. **Data Flow Diagram** (`data_flow.puml`)
- **Purpose**: Activity diagram showing data transformation and processing steps
- **Shows**: Vietnamese text preprocessing, intent classification, slot extraction by intent type
- **Use Case**: Understanding how data flows and transforms through the NLU pipeline

### 5. **Deployment Diagram** (`deployment_diagram.puml`)
- **Purpose**: Infrastructure and deployment architecture
- **Shows**: Production setup, development environment, external services, scaling strategies
- **Use Case**: Deployment planning and infrastructure setup

## 🛠️ How to Use These Diagrams

### Online Rendering
1. **PlantUML Online Server**: Copy diagram content to http://www.plantuml.com/plantuml/uml/
2. **VS Code Extension**: Install "PlantUML" extension and preview diagrams directly
3. **GitHub**: Some viewers automatically render PlantUML in GitHub

### Local Rendering
```bash
# Install PlantUML
sudo apt-get install plantuml  # Ubuntu/Debian
brew install plantuml          # macOS

# Generate PNG images
plantuml docs/*.puml

# Generate SVG images
plantuml -tsvg docs/*.puml
```

### Integration with Documentation
```markdown
# In your README or documentation
![Architecture Overview](docs/architecture_overview.png)
![Processing Workflow](docs/processing_workflow.png)
```

## 📋 Diagram Details

### Architecture Overview Features
- **Component Layering**: Clear separation of API, core services, and data layers
- **Data Flow**: Shows how data moves between components
- **External Dependencies**: Configuration, logging, and storage systems
- **Notes**: Key component responsibilities and technologies

### Processing Workflow Features
- **Request Lifecycle**: From HTTP request to JSON response
- **Caching Strategy**: Cache hit/miss scenarios
- **Intent-Based Processing**: Different paths for different intents
- **Error Handling**: Exception handling at each stage
- **Performance Monitoring**: Metrics collection throughout

### Class Diagram Features
- **Complete Class Structure**: All classes with methods and properties
- **Inheritance Hierarchy**: Exception classes and base classes
- **Dependency Relationships**: How classes interact and depend on each other
- **Package Organization**: Logical grouping of related classes

### Data Flow Features
- **Step-by-Step Processing**: Detailed transformation at each stage
- **Vietnamese Preprocessing**: Unicode normalization, synonym expansion
- **Intent-Specific Paths**: Different slot extraction for each intent type
- **Validation & Normalization**: Data cleaning and standardization
- **Performance Optimizations**: Caching and efficiency measures

### Deployment Features
- **Multi-Environment Setup**: Development, staging, production configurations
- **Scaling Strategies**: Horizontal and vertical scaling options
- **External Services**: Monitoring, CI/CD, and infrastructure services
- **Security Considerations**: SSL, rate limiting, authentication

## 🎯 Use Cases by Role

### **Developers**
- **Class Diagram**: Understanding code structure for development
- **Processing Workflow**: Debugging and feature development
- **Data Flow**: Algorithm understanding and optimization

### **DevOps Engineers**
- **Deployment Diagram**: Infrastructure planning and setup
- **Architecture Overview**: Service dependencies and scaling needs

### **Product Managers**
- **Processing Workflow**: Understanding system capabilities and limitations
- **Architecture Overview**: High-level system understanding for planning

### **QA Engineers**
- **Data Flow**: Test case development and edge case identification
- **Processing Workflow**: Error scenario testing

### **Documentation Writers**
- **All Diagrams**: Creating comprehensive technical documentation
- **Architecture Overview**: System overview for user guides

## 🔄 Updating Diagrams

When modifying the codebase, update relevant diagrams:

1. **Code Changes**: Update class diagram for new classes/methods
2. **API Changes**: Update processing workflow for new endpoints
3. **Architecture Changes**: Update architecture overview for new components
4. **Data Processing Changes**: Update data flow for new processing steps
5. **Deployment Changes**: Update deployment diagram for new infrastructure

## 📝 Best Practices

### Diagram Maintenance
- **Keep Synchronized**: Update diagrams when code changes
- **Version Control**: Include diagrams in git repository
- **Review Process**: Include diagram updates in code reviews

### Readability
- **Clear Naming**: Use descriptive names for components and relationships
- **Consistent Styling**: Use consistent colors and formatting
- **Appropriate Detail**: Balance detail with readability

### Documentation Integration
- **Link to Code**: Reference specific files and line numbers
- **Explain Decisions**: Include notes explaining architectural decisions
- **Use Cases**: Document when and how to use each diagram

## 🔗 Related Documentation

- **README.md**: Main project documentation
- **API Documentation**: FastAPI auto-generated docs at `/docs`
- **Code Comments**: Inline documentation in source code
- **Configuration Guide**: Environment variables and settings

These diagrams provide a comprehensive visual guide to understanding, developing, and deploying the Vietnamese NLU Service. They serve as both development tools and documentation artifacts for the project.